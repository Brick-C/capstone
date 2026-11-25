#!/usr/bin/env python3
"""Camera + Hands + Pose + both TFLite interpreters in ONE process: the real memory / speed picture for the live app.
Needs bench_pipeline.py in the same folder (reuses its memory helpers). Run it inside bdsl-env (with system site packages on,
so picamera2 is importable), with swap OFF (sudo swapoff -a). Stand in your signing pose while it runs.

  python bench_live.py --af auto-once --rotate180 --frames 150

Frame preparation is the live app's: flip -> resize to width 480 -> BGR2RGB. picamera2 'RGB888' arrays are already BGR-ordered."""
import argparse, json, platform, sys, time, types
from bench_pipeline import mem_mb, Watcher, pct, vcgencmd

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--frames', type=int, default=150)
    ap.add_argument('--af', choices=['continuous', 'manual', 'auto-once'], default='auto-once')
    ap.add_argument('--lens', type=float, default=1.0)
    ap.add_argument('--rotate180', action='store_true')
    ap.add_argument('--no-stub-matplotlib', action='store_true')
    ap.add_argument('--static-model', default='models/static_mlp_int8.tflite')
    ap.add_argument('--dynamic-model', default='models/dynamic_transformer_distilled_int8.tflite')
    a = ap.parse_args()

    stages = []
    def snap(label):
        m = mem_mb(); m['stage'] = label; stages.append(m)
        print(f"{label:<34} RSS {m['VmRSS']:7.1f}  HWM {m['VmHWM']:7.1f}  avail {m['MemAvailable']:7.1f}  swap-used {m['SwapTotal'] - m['SwapFree']:6.1f}  (MB)")

    snap('python started')
    watcher = Watcher(); watcher.start()
    board_before = {'temp': vcgencmd('measure_temp'), 'throttled': vcgencmd('get_throttled')}
    import numpy as np;                    snap('+ numpy')
    import cv2;                            snap('+ cv2')
    if not a.no_stub_matplotlib:
        for _n in ('matplotlib', 'matplotlib.pyplot'):
            sys.modules[_n] = types.ModuleType(_n)
    import mediapipe as mp;                snap('+ mediapipe import')
    from ai_edge_litert.interpreter import Interpreter
    from picamera2 import Picamera2
    from libcamera import controls, Transform;  snap('+ picamera2 import')

    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.4, min_tracking_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.4, min_tracking_confidence=0.5)
    snap('+ detectors constructed')
    interps = {}
    for name, path in (('static', a.static_model), ('dynamic', a.dynamic_model)):
        it = Interpreter(model_path=path); it.allocate_tensors(); interps[name] = it
    snap('+ both interpreters allocated')

    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'},
                                                 controls={'FrameRate': a.fps},
                                                 transform=Transform(hflip=a.rotate180, vflip=a.rotate180)))
    cam.start()
    if a.af == 'continuous':
        cam.set_controls({'AfMode': controls.AfModeEnum.Continuous})
    elif a.af == 'auto-once':
        pw, ph = cam.camera_properties['PixelArraySize']
        cam.set_controls({'AfMode': controls.AfModeEnum.Auto, 'AfMetering': controls.AfMeteringEnum.Windows,
                          'AfWindows': [(pw // 3, ph // 4, pw // 3, ph // 2)]})
        print('autofocus cycle succeeded:', cam.autofocus_cycle())
    else:
        cam.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': a.lens})
    time.sleep(1.0)
    snap('+ camera started')

    t_cap, t_prep, t_hands, t_pose, t_proc, stamps, ages = [], [], [], [], [], [], []
    any_hands, n = 0, 0
    while n < a.frames:
        t0 = time.perf_counter()
        arrays, meta = cam.capture_arrays(['main'])      # waits for a frame
        frame = arrays[0]
        t1 = time.perf_counter()
        stamps.append(meta['SensorTimestamp'])
        ages.append((time.clock_gettime_ns(time.CLOCK_BOOTTIME) - meta['SensorTimestamp']) / 1e6)
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        hr = hands.process(rgb); t3 = time.perf_counter()
        pose.process(rgb); t4 = time.perf_counter()
        any_hands += int(bool(hr.multi_hand_landmarks))
        t_cap.append((t1 - t0) * 1000); t_prep.append((t2 - t1) * 1000); t_hands.append((t3 - t2) * 1000)
        t_pose.append((t4 - t3) * 1000); t_proc.append((t4 - t1) * 1000)
        n += 1
        if n == 1:
            snap('after FIRST frame (models load)')
    snap(f'after {a.frames} frames')
    watcher.stop_flag.set()
    cam.stop(); cam.close()

    warm = slice(10, None)
    gaps = [(b - a_) / 1e6 for a_, b in zip(stamps[10:], stamps[11:])]      # ms between the frames we actually received
    stat = lambda v: {'mean': float(np.mean(v[warm])), 'p50': pct(v[warm], 50), 'p95': pct(v[warm], 95)}
    res = {'host': platform.node(), 'frames': n, 'size': [a.width, a.height], 'af': a.af, 'rotate180': a.rotate180,
           'stub_matplotlib': not a.no_stub_matplotlib, 'stages': stages,
           'ms': {'capture_wait': stat(t_cap), 'prep': stat(t_prep), 'hands': stat(t_hands), 'pose': stat(t_pose),
                  'process_total': stat(t_proc)},
           'processed_fps': 1000 / float(np.mean(t_proc[warm])),
           'sensor_gap_ms': {'mean': float(np.mean(gaps)), 'p95': pct(gaps, 95)},     # ~67 ms if no frames dropped at 15 fps
           'frame_age_ms_at_receipt': {'mean': float(np.mean(ages[warm])), 'p95': pct(ages[warm], 95)},  # assumes CLOCK_BOOTTIME; ignore if absurd
           'hand_detect_rate': any_hands / n,
           'peak_VmHWM_MB': stages[-1]['VmHWM'], 'min_MemAvailable_MB': watcher.min_avail,
           'min_SwapFree_MB': watcher.min_swapfree, 'MemTotal_MB': stages[-1]['MemTotal'],
           'board_before': board_before, 'board_after': {'temp': vcgencmd('measure_temp'), 'throttled': vcgencmd('get_throttled')}}
    fn = f"bench_live_{platform.node()}.json"
    json.dump(res, open(fn, 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'stages'}, indent=2)); print('saved', fn)
