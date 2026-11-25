#!/usr/bin/env python3
"""Does giving MediaPipe more CPU threads make Hands + Pose faster on the Pi, without changing any output?
MediaPipe's python solutions ask for an XNNPACK delegate with NO thread count; as far as we can tell that means ONE thread, so
three of the four cores idle (taskset -c 0 made no difference, and cpu/wall is ~1.0 below). This script sets the thread count of
every CPU InferenceCalculator (models, pre/post-processing and thresholds untouched) and measures the per-frame cost.

Run each setting in its OWN process (memory peaks are per process):
  python bench_threads.py --threads 0 --clip golden/W008S02F_12.mp4      # 0 = MediaPipe default (unpatched)
  python bench_threads.py --threads 2 ...    --threads 3 ...    --threads 4 ...
  python bench_threads.py --threads 4 --parallel ...                      # Hands and Pose in two Python threads at once
  python bench_threads.py --threads 4 --save-out t4.npz ; python bench_threads.py --threads 0 --save-out t0.npz ; then --compare t0.npz t4.npz

Frame prep: resize to width 480 -> RGB (no mirror), like dynamic_clip_test.py."""
import argparse, sys, time, types, threading
from concurrent.futures import ThreadPoolExecutor


def patch_xnnpack_threads(n):
    from mediapipe.python import solution_base as sb
    from mediapipe.calculators.tensor import inference_calculator_pb2 as ic
    orig = sb.SolutionBase._modify_calculator_options
    seen = []

    def wrapped(self, cfg, params):
        orig(self, cfg, params)
        for node in cfg.node:
            if node.calculator in ('InferenceCalculatorCpu', 'InferenceCalculator'):
                node.options.Extensions[ic.InferenceCalculatorOptions.ext].delegate.xnnpack.num_threads = n
                seen.append(node.name)
    sb.SolutionBase._modify_calculator_options = wrapped
    return seen


def mem():
    out = {}
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(('VmRSS', 'VmHWM')):
                out[line.split(':')[0]] = int(line.split()[1]) / 1024
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable'):
                out['MemAvailable'] = int(line.split()[1]) / 1024
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=0, help='0 = leave MediaPipe default')
    ap.add_argument('--parallel', action='store_true')
    ap.add_argument('--clip', default=None)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--save-out', default=None)
    ap.add_argument('--compare', nargs=2, default=None)
    a = ap.parse_args()

    import numpy as np
    if a.compare:
        x, y = np.load(a.compare[0]), np.load(a.compare[1])
        same = (x['n_hands'] == y['n_hands']).all() and (x['has_pose'] == y['has_pose']).all()
        d = max(float(np.abs(x['hand'] - y['hand']).max()), float(np.abs(x['pose'] - y['pose']).max()))
        print(f'same detections on every frame: {same}; max abs landmark difference: {d:.3e}')
        return
    if not a.clip:
        sys.exit('--clip is required')
    import cv2
    for _n in ('matplotlib', 'matplotlib.pyplot'):
        sys.modules[_n] = types.ModuleType(_n)
    import mediapipe as mp
    patched = patch_xnnpack_threads(a.threads) if a.threads > 0 else []
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.4, min_tracking_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.4, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(a.clip)
    frames = []
    while len(frames) < a.frames:
        ok, f = cap.read()
        if not ok:
            if not frames:
                sys.exit('cannot read clip')
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
        h, w = f.shape[:2]
        frames.append(cv2.cvtColor(cv2.resize(f, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB))
    cap.release()

    pool = ThreadPoolExecutor(2) if a.parallel else None
    th, tp, tt, hand_out, pose_out, nh, hp = [], [], [], [], [], [], []
    c0, w0 = time.process_time(), time.perf_counter()
    min_avail = 1e9
    for i, rgb in enumerate(frames):
        t0 = time.perf_counter()
        if pool:
            fh, fp = pool.submit(hands.process, rgb), pool.submit(pose.process, rgb)
            r, p = fh.result(), fp.result()
            t1 = t2 = time.perf_counter()
        else:
            r = hands.process(rgb); t1 = time.perf_counter()
            p = pose.process(rgb); t2 = time.perf_counter()
        th.append(t1 - t0); tp.append(t2 - t1); tt.append(t2 - t0)
        hv = np.zeros((2, 21, 3)); k = 0
        if r.multi_hand_landmarks:
            for lm in r.multi_hand_landmarks[:2]:
                hv[k] = [(q.x, q.y, q.z) for q in lm.landmark]; k += 1
        pv = np.zeros((33, 4))
        if p.pose_landmarks is not None:
            pv[:] = [(q.x, q.y, q.z, q.visibility) for q in p.pose_landmarks.landmark]
        hand_out.append(hv); pose_out.append(pv); nh.append(k); hp.append(p.pose_landmarks is not None)
        if i % 10 == 0:
            min_avail = min(min_avail, mem()['MemAvailable'])
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    w = slice(5, None)
    m = mem()
    print(f"threads={a.threads or 'default'}{' parallel' if a.parallel else ''}: patched nodes {len(patched)} | "
          f"hands {1000 * np.mean(th[w]):.0f} ms  pose {1000 * np.mean(tp[w]):.0f} ms  "
          f"frame total {1000 * np.mean(tt[w]):.0f} ms (p95 {1000 * np.percentile(tt[w], 95):.0f}) = {1 / np.mean(tt[w]):.2f} fps | "
          f"cpu/wall {cpu / wall:.2f} | peak RSS {m['VmHWM']:.0f} MB, min available {min_avail:.0f} MB")
    if a.save_out:
        np.savez(a.save_out, hand=np.array(hand_out), pose=np.array(pose_out), n_hands=np.array(nh), has_pose=np.array(hp))


if __name__ == '__main__':
    main()
