#!/usr/bin/env python3
"""Stage-by-stage memory + per-frame MediaPipe cost, using the live app's frame preparation
(flip -> resize to width 480 -> BGR->RGB) on a real clip. Run once per --detectors tier, SEPARATE processes
(VmHWM is a per-process high-water mark; never compare tiers inside one process).

  --detectors both       Hands + Holistic, exactly the validated v7 live pipeline (Tier A)
  --detectors handspose  Hands + standalone Pose(lite) (Tier C -- same pose block as Holistic, see the plan)
  --detectors holistic   Holistic only (Tier B -- NOT validated; see the plan before trusting its output)
  --skip-pandas          do not import pandas (measures what dropping it would save; features need it today)
  --stub-matplotlib      replace matplotlib by an empty stub before importing mediapipe (it only needs it for plotting helpers)"""
import argparse, json, platform, subprocess, sys, threading, time

FIELDS_PROC = ('VmRSS', 'VmHWM', 'VmSwap')
FIELDS_SYS = ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')


def mem_mb():
    """Process + system memory in MB. Linux /proc on the Pi; psutil fallback is for dev-laptop testing only."""
    out = {}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                k = line.split(':')[0]
                if k in FIELDS_PROC:
                    out[k] = int(line.split()[1]) / 1024
        with open('/proc/meminfo') as f:
            for line in f:
                k = line.split(':')[0]
                if k in FIELDS_SYS:
                    out[k] = int(line.split()[1]) / 1024
    except FileNotFoundError:
        import psutil
        mi = psutil.Process().memory_info(); vm = psutil.virtual_memory(); sw = psutil.swap_memory()
        out = {'VmRSS': mi.rss / 2**20, 'VmHWM': getattr(mi, 'peak_wset', mi.rss) / 2**20, 'VmSwap': 0.0,
               'MemTotal': vm.total / 2**20, 'MemAvailable': vm.available / 2**20,
               'SwapTotal': sw.total / 2**20, 'SwapFree': (sw.total - sw.used) / 2**20}
    return out


def vcgencmd(*args):
    try:
        return subprocess.check_output(['vcgencmd', *args], text=True, timeout=5).strip()
    except Exception:
        return None


class Watcher(threading.Thread):
    """Samples SYSTEM memory in the background: VmHWM only sees this process, but the camera
    pipeline, aplay and the OS also eat the same 512 MB."""
    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period, self.stop_flag = period, threading.Event()
        self.min_avail, self.min_swapfree = float('inf'), float('inf')

    def run(self):
        while not self.stop_flag.is_set():
            m = mem_mb()
            self.min_avail = min(self.min_avail, m['MemAvailable'])
            self.min_swapfree = min(self.min_swapfree, m['SwapFree'])
            time.sleep(self.period)


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(round(q / 100 * (len(a) - 1))))]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--detectors', choices=['both', 'handspose', 'holistic'], required=True)
    ap.add_argument('--skip-pandas', action='store_true')
    ap.add_argument('--stub-matplotlib', action='store_true')
    ap.add_argument('--clip', required=True, help='a real .mp4 from the golden set')
    ap.add_argument('--static-model', default='models/static_mlp_int8.tflite')
    ap.add_argument('--dynamic-model', default='models/dynamic_transformer_distilled_int8.tflite')
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--no-flip', action='store_true', help='live app flips; keep that unless a parity test says otherwise')
    a = ap.parse_args()

    stages = []
    def snap(label):
        m = mem_mb(); m['stage'] = label; stages.append(m)
        print(f"{label:<34} RSS {m['VmRSS']:7.1f}  HWM {m['VmHWM']:7.1f}  avail {m['MemAvailable']:7.1f}  swap-used {m['SwapTotal'] - m['SwapFree']:6.1f}  (MB)")

    snap('python started')
    watcher = Watcher(); watcher.start()
    t_board = {'temp': vcgencmd('measure_temp'), 'throttled': vcgencmd('get_throttled')}
    import numpy as np;                    snap('+ numpy')
    import cv2;                            snap('+ cv2')
    if a.stub_matplotlib:                   # mediapipe imports matplotlib only for plotting helpers we never call
        import types
        for _n in ('matplotlib', 'matplotlib.pyplot'):
            sys.modules[_n] = types.ModuleType(_n)
    if not a.skip_pandas:
        import pandas as pd;               snap('+ pandas (needed by interpolate_gaps)')
    import mediapipe as mp;                snap('+ mediapipe import')
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter

    hands = body = None
    if a.detectors in ('both', 'handspose'):
        hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                         min_detection_confidence=0.4, min_tracking_confidence=0.5)
    if a.detectors in ('both', 'holistic'):
        body = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0,
                                              min_detection_confidence=0.4, min_tracking_confidence=0.5)
    else:                                   # handspose: standalone Pose(lite) gives the same pose block
        body = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                      min_detection_confidence=0.4, min_tracking_confidence=0.5)
    snap('+ detectors constructed')

    interps = {}
    for name, path in (('static', a.static_model), ('dynamic', a.dynamic_model)):
        it = Interpreter(model_path=path); it.allocate_tensors(); interps[name] = it
    snap('+ both interpreters allocated')

    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        sys.exit(f'cannot open clip: {a.clip}')
    t_hands, t_holi, t_total, any_hands, any_holi, n = [], [], [], 0, 0, 0
    while n < a.frames:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)                  # loop the clip
            ok, frame = cap.read()
            if not ok:
                sys.exit('clip has no readable frames')
        t0 = time.perf_counter()
        if not a.no_flip:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        if hands is not None:
            hr = hands.process(rgb); t2 = time.perf_counter()
            any_hands += int(bool(hr.multi_hand_landmarks))
        else:
            t2 = t1
        ho = body.process(rgb); t3 = time.perf_counter()
        any_holi += int(bool(getattr(ho, 'right_hand_landmarks', None) or getattr(ho, 'left_hand_landmarks', None)))
        t_hands.append((t2 - t1) * 1000); t_holi.append((t3 - t2) * 1000); t_total.append((t3 - t0) * 1000)
        n += 1
        if n == 1:
            snap('after FIRST frame (models load)')
    snap(f'after {a.frames} frames')

    rng = np.random.default_rng(0)
    for name, it in interps.items():
        d = it.get_input_details()[0]
        x = (rng.integers(-128, 128, size=d['shape'], dtype=np.int8) if d['dtype'] == np.int8
             else rng.standard_normal(d['shape']).astype(d['dtype']))
        it.set_tensor(d['index'], x); it.invoke()
    snap('after one invoke per model')

    watcher.stop_flag.set()
    warm = slice(10, None)                                       # drop first frames (graph warm-up)
    res = {'detectors': a.detectors, 'host': platform.node(), 'frames': n, 'flip': not a.no_flip,
           'stages': stages,
           'per_frame_ms': {k: {'mean': float(np.mean(v[warm])), 'p50': pct(v[warm], 50), 'p95': pct(v[warm], 95)}
                            for k, v in (('hands', t_hands), ('body (holistic or pose)', t_holi), ('prep+detect', t_total))},
           'implied_fps': 1000 / float(np.mean(t_total[warm])),
           'hand_detect_rate': {'hands': any_hands / n if hands is not None else None,
                                'holistic_hands': any_holi / n if a.detectors != 'handspose' else None},
           'skip_pandas': a.skip_pandas, 'stub_matplotlib': a.stub_matplotlib,
           'peak_VmHWM_MB': stages[-1]['VmHWM'], 'min_MemAvailable_MB': watcher.min_avail,
           'min_SwapFree_MB': watcher.min_swapfree, 'MemTotal_MB': stages[-1]['MemTotal'],
           'board_before': t_board, 'board_after': {'temp': vcgencmd('measure_temp'), 'throttled': vcgencmd('get_throttled')}}
    fn = f"bench_pipeline_{a.detectors}{'_nopandas' if a.skip_pandas else ''}{'_stubmpl' if a.stub_matplotlib else ''}_{platform.node()}.json"
    json.dump(res, open(fn, 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'stages'}, indent=2)); print('saved', fn)
