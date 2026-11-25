#!/usr/bin/env python3
"""LIVE dynamic-sign experiment on the Pi, with the camera, Hands, Pose and the dynamic model ALL loaded at once (the real
resource situation of a live app). Frames are processed as fast as the Pi can (about 2-3 per second), so SIGN IN SLOW MOTION:
a normal sign is ~90 frames at 30 fps; at ~2.5 frames/s you need to take about 35-40 s over the sign to give the model a
similar number of frames. This is a feasibility / resource test, NOT a usable recogniser: signing at normal speed gives the
model only a handful of frames (laptop test: top-1 0.2 at 2-3 fps equivalent).

  python live_dynamic_demo.py --af auto-once --rotate180 --seconds 60 --pose-every 2
  python live_dynamic_demo.py --clip golden/W008S02F_12.mp4          # same loop, frames from a file (logic test, no camera)

While it runs it prints one line per processed frame (hands found, ms, free memory) and every 10 frames the model's current guess.
At the end: final answer, plus peak memory, minimum free memory, CPU temperature, throttling.
Feature code is copied verbatim from 05_Fusion_Live_Test_v7.ipynb (interpolate_gaps: numpy version, identical to pandas)."""
import argparse, json, subprocess, sys, time, types
from pathlib import Path


def patch_xnnpack_threads(n):
    from mediapipe.python import solution_base as sb
    from mediapipe.calculators.tensor import inference_calculator_pb2 as ic
    orig = sb.SolutionBase._modify_calculator_options

    def wrapped(self, cfg, params):
        orig(self, cfg, params)
        for node in cfg.node:
            if node.calculator in ('InferenceCalculatorCpu', 'InferenceCalculator'):
                node.options.Extensions[ic.InferenceCalculatorOptions.ext].delegate.xnnpack.num_threads = n
    sb.SolutionBase._modify_calculator_options = wrapped


def sysmem():
    out = {}
    try:
        for line in open('/proc/self/status'):
            if line.startswith(('VmRSS', 'VmHWM')):
                out[line.split(':')[0]] = int(line.split()[1]) / 1024
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable'):
                out['MemAvailable'] = int(line.split()[1]) / 1024
    except OSError:
        pass
    return out


def vcgencmd(*args):
    try:
        return subprocess.check_output(['vcgencmd', *args], text=True, timeout=5).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/dynamic_transformer_distilled_int8.tflite')
    ap.add_argument('--meta', default='metadata')
    ap.add_argument('--seconds', type=float, default=60, help='stop collecting after this long (or at the model max of frames)')
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--pose-every', type=int, default=1)
    ap.add_argument('--guess-every', type=int, default=10, help='print the model guess every N processed frames (0 = only at the end)')
    ap.add_argument('--mirror', action='store_true')
    ap.add_argument('--width', type=int, default=480, help='camera frame size given to Hands (training features used full 1280x720 frames; try 960 or 1280)')
    ap.add_argument('--height', type=int, default=270)
    ap.add_argument('--save-frames', type=int, default=0, help='save every N-th processed frame as a JPEG in live_frames/ (R/L marks = hand found), to see what the camera sees')
    ap.add_argument('--confirm-conf', type=float, default=0.8, help='a word is DETECTED when it is the top guess with at least this confidence ...')
    ap.add_argument('--confirm-checks', type=int, default=3, help='... on this many guess checks in a row (with a hand visible in >= 20%% of the frames so far)')
    ap.add_argument('--stop-on-detect', action='store_true', help='stop collecting as soon as a word is DETECTED (like the notebook router ending a buffer)')
    ap.add_argument('--short-exposure', action='store_true', help='camera prefers a shorter exposure (less motion blur, more noise): try it with a lamp in front of you')
    ap.add_argument('--clip', default=None, help='use a video file instead of the camera (laptop logic test)')
    ap.add_argument('--rotate180', action='store_true')
    ap.add_argument('--af', choices=['continuous', 'manual', 'auto-once'], default='auto-once')
    ap.add_argument('--lens', type=float, default=1.0)
    a = ap.parse_args()

    import numpy as np
    import cv2
    for _n in ('matplotlib', 'matplotlib.pyplot'):
        sys.modules[_n] = types.ModuleType(_n)
    import mediapipe as mp
    if a.threads > 0:
        patch_xnnpack_threads(a.threads)
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter

    meta = Path(a.meta)
    idx_to_label = json.loads((meta / 'dynamic_index_to_label.json').read_text(encoding='utf-8'))
    idx_to_bangla = json.loads((meta / 'dynamic_index_to_bangla.json').read_text(encoding='utf-8'))

    # ---- everything loaded at once, on purpose ----
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.4, min_tracking_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.4, min_tracking_confidence=0.5)
    it = Interpreter(model_path=a.model); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    DYNAMIC_MAX_LEN = inp['shape'][1]
    print(f'loaded Hands + Pose + dynamic model: {sysmem()}', flush=True)

    # ---- verbatim from the notebook ----
    def quantize_input(sample, input_detail):
        if input_detail['dtype'] == np.int8:
            scale, zero_point = input_detail['quantization']
            return np.clip(np.round(sample / scale + zero_point), -128, 127).astype(np.int8)
        return sample.astype(input_detail['dtype'])

    def dequantize_output(raw, output_detail):
        if output_detail['dtype'] == np.int8:
            scale, zero_point = output_detail['quantization']
            return (raw.astype(np.float32) - zero_point) * scale
        return raw

    def predict_tflite(interpreter, input_detail, output_detail, x):
        interpreter.set_tensor(input_detail['index'], quantize_input(x, input_detail))
        interpreter.invoke()
        return dequantize_output(interpreter.get_tensor(output_detail['index']), output_detail)[0]

    def extract_hands_lr(hands_results):
        right, left = np.zeros(63), np.zeros(63)
        if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
            for lm, handedness in zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness):
                label = handedness.classification[0].label
                coords = np.array([[p.x, p.y, p.z] for p in lm.landmark]).flatten()
                if label == 'Right':
                    right = coords
                else:
                    left = coords
        return right, left

    def extract_pose_keypoints(holistic_results):
        if holistic_results.pose_landmarks is None:
            return np.zeros(24)
        key_ids = [11, 12, 13, 14, 15, 16]
        lm = holistic_results.pose_landmarks.landmark
        return np.array([[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility] for i in key_ids]).flatten()

    def normalize_hand(hand_63):
        if not np.any(hand_63):
            return hand_63
        coords = hand_63.reshape(21, 3).copy()
        wrist = coords[0].copy()
        coords = coords - wrist
        palm_size = np.linalg.norm(coords[9])
        if palm_size < 1e-6:
            palm_size = 1.0
        coords = coords / palm_size
        return coords.flatten()

    def normalize_pose(pose_24):
        coords = pose_24.reshape(6, 4).copy()
        left_shoulder, right_shoulder = coords[0, :3], coords[1, :3]
        mid = (left_shoulder + right_shoulder) / 2
        shoulder_width = np.linalg.norm(right_shoulder - left_shoulder)
        if shoulder_width < 1e-6:
            shoulder_width = 1.0
        coords[:, :3] = (coords[:, :3] - mid) / shoulder_width
        return coords.flatten()

    def interpolate_gaps(landmarks, mask):
        n_frames = len(mask)
        if mask.sum() == 0 or mask.sum() == n_frames:
            return landmarks.copy()
        valid = np.flatnonzero(mask != 0)
        x = np.arange(n_frames)
        out_arr = np.empty(landmarks.shape, dtype=np.float64)
        for j in range(landmarks.shape[1]):
            out_arr[:, j] = np.interp(x, valid, landmarks[valid, j])
        return out_arr.astype(np.float32)

    def build_dynamic_feature_sequence(frame_buffer):
        right_raw  = np.array([f[0] for f in frame_buffer], dtype=np.float32)
        left_raw   = np.array([f[1] for f in frame_buffer], dtype=np.float32)
        pose_raw   = np.array([f[2] for f in frame_buffer], dtype=np.float32)
        right_mask = np.array([f[3] for f in frame_buffer], dtype=np.float32)
        left_mask  = np.array([f[4] for f in frame_buffer], dtype=np.float32)
        right_interp = interpolate_gaps(right_raw, right_mask)
        left_interp  = interpolate_gaps(left_raw, left_mask)
        right_norm = np.array([normalize_hand(f) for f in right_interp], dtype=np.float32)
        left_norm  = np.array([normalize_hand(f) for f in left_interp], dtype=np.float32)
        pose_norm  = np.array([normalize_pose(f) for f in pose_raw], dtype=np.float32)
        features = np.concatenate([
            right_norm, left_norm, pose_norm,
            right_mask.reshape(-1, 1), left_mask.reshape(-1, 1)
        ], axis=1).astype(np.float32)
        out_seq = np.zeros((DYNAMIC_MAX_LEN, 152), dtype=np.float32)
        trimmed = features[:DYNAMIC_MAX_LEN]
        out_seq[:len(trimmed), :] = trimmed
        return out_seq[np.newaxis, ...]
    # ---- end verbatim ----

    def guess(buf):
        probs = predict_tflite(it, inp, out, build_dynamic_feature_sequence(buf))
        order = np.argsort(probs)[::-1][:3]
        return order, probs

    # ---- frame source ----
    cam = None
    if a.clip:
        cap = cv2.VideoCapture(a.clip)

        def next_frame():
            ok, f = cap.read()
            if not ok:
                return None
            if a.mirror:
                f = cv2.flip(f, 1)
            h, w = f.shape[:2]
            return cv2.cvtColor(cv2.resize(f, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
    else:
        from picamera2 import Picamera2
        from libcamera import controls, Transform
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'},
                                                     controls={'FrameRate': 15},
                                                     transform=Transform(hflip=a.rotate180, vflip=a.rotate180)))
        cam.start()
        if a.short_exposure:
            cam.set_controls({'AeExposureMode': controls.AeExposureModeEnum.Short})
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

        def next_frame():
            bgr = cam.capture_array('main')[:, :, :3]                 # BGR-ordered, rotated by the ISP
            if a.mirror:
                bgr = cv2.flip(bgr, 1)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        for s in (3, 2, 1):
            print(f'starting in {s} ... (then sign in SLOW MOTION, about 35-40 s for the whole sign)', flush=True); time.sleep(1)
        print('>>> GO', flush=True)

    # ---- the live loop ----
    buf, p = [], np.zeros(24)
    last_top, stable, detected = None, 0, None
    min_avail, peak_rss, temps, times = 1e9, 0.0, [], []
    t_start = time.perf_counter()
    try:
        while time.perf_counter() - t_start < a.seconds and len(buf) < DYNAMIC_MAX_LEN:
            rgb = next_frame()
            if rgb is None:
                break
            t0 = time.perf_counter()
            right, left = extract_hands_lr(hands.process(rgb))
            if len(buf) % a.pose_every == 0:
                p = extract_pose_keypoints(pose.process(rgb))
            buf.append((right, left, p, 1.0 if np.any(right) else 0.0, 1.0 if np.any(left) else 0.0))
            dt = (time.perf_counter() - t0) * 1000
            times.append(dt)
            m = sysmem()
            min_avail = min(min_avail, m.get('MemAvailable', min_avail)); peak_rss = max(peak_rss, m.get('VmHWM', 0))
            line = (f"t={time.perf_counter() - t_start:5.1f}s f={len(buf):3d} hands R{int(buf[-1][3])} L{int(buf[-1][4])}  {dt:4.0f} ms  "
                    f"avail {m.get('MemAvailable', float('nan')):4.0f} MB  rss {m.get('VmRSS', float('nan')):4.0f} MB")
            if a.guess_every and len(buf) % a.guess_every == 0:
                tg = time.perf_counter()
                order, probs = guess(buf)
                top1, conf = int(order[0]), float(probs[order[0]])
                line += f"  | guess now: {idx_to_label.get(str(top1))} {conf:.2f} ({(time.perf_counter() - tg) * 1000:.0f} ms)"
                temps.append(vcgencmd('measure_temp'))
                presence_now = float(np.mean([(f[3] > 0 or f[4] > 0) for f in buf]))
                if presence_now >= 0.2 and conf >= a.confirm_conf:
                    stable = stable + 1 if top1 == last_top else 1
                    last_top = top1
                else:
                    stable, last_top = 0, None
                if stable >= a.confirm_checks and detected != top1:
                    detected = top1
                    line += f"\n    >>> DETECTED: {idx_to_label.get(str(top1))} [{idx_to_bangla.get(str(top1), '?')}]  after {len(buf)} frames / {time.perf_counter() - t_start:.0f} s"
            print(line, flush=True)
            if a.stop_on_detect and detected is not None:
                break
            if a.save_frames and len(buf) % a.save_frames == 1:
                Path('live_frames').mkdir(exist_ok=True)
                img = np.ascontiguousarray(rgb[:, :, ::-1])
                cv2.putText(img, f"f{len(buf)} R{int(buf[-1][3])} L{int(buf[-1][4])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imwrite(f'live_frames/f{len(buf):03d}.jpg', img)
    except KeyboardInterrupt:
        print('\n(stopped by Ctrl+C)')
    finally:
        if cam is not None:
            cam.stop(); cam.close()

    # ---- final answer ----
    print()
    if not buf:
        print('no frames collected'); return
    order, probs = guess(buf)
    presence = float(np.mean([(f[3] > 0 or f[4] > 0) for f in buf]))
    top = ' | '.join(f"{idx_to_label.get(str(int(i)))} {probs[i]:.2f}" for i in order)
    print(f'FINAL ({len(buf)} frames, hand visible in {presence:.0%}): {top}')
    if detected is not None:
        print(f"   first stable detection during the run: {idx_to_label.get(str(detected))} [{idx_to_bangla.get(str(detected), '?')}]  (this is the answer to trust; the FINAL line above also counts the idle frames at the end)")
    if presence < 0.2:
        print('   NO HANDS found: this answer is meaningless')
    else:
        print(f"   best: {idx_to_label.get(str(int(order[0])))} [{idx_to_bangla.get(str(int(order[0])), '?')}]"
              + ('   (low hand presence: the notebook would discard it)' if presence < 0.5 else ''))
    wall = time.perf_counter() - t_start
    print(f'speed: {len(buf) / wall:.2f} frames/s, mean {np.mean(times[5:] or times):.0f} ms per frame (Hands + Pose{"" if a.pose_every == 1 else f" every {a.pose_every}"})')
    print(f'resources: peak process memory {peak_rss:.0f} MB, lowest free memory {min_avail:.0f} MB, '
          f'temperature {temps[-1] if temps else vcgencmd("measure_temp")}, {vcgencmd("get_throttled")}')


if __name__ == '__main__':
    main()
