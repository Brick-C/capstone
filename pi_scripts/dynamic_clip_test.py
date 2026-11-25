#!/usr/bin/env python3
"""DYNAMIC-sign test for the Pi, clip-level (no motion router): a whole clip -> Hands + Pose(lite) every frame ->
152-D features -> dynamic transformer (int8) -> top-3 words. Not real-time: the Pi needs about 0.8 s per frame,
so a 3 s sign (about 90 frames) takes about 75 s to analyse. That is fine for checking the model and the pipeline.

  # 1) clips you already have (golden clips / dataset folders; the folder name is used as the true label)
  python dynamic_clip_test.py --clip golden/W008S02F_12.mp4
  python dynamic_clip_test.py --clip-dir datasets/dynamic_raw --per-class 1 --classes dada-nana,bhai

  # 2) record yourself with the Pi camera at 30 fps (frames saved to disk first, analysed afterwards)
  python dynamic_clip_test.py --record 4 --rotate180 --save-video my_sign.avi
  python dynamic_clip_test.py --replay recorded_frames.npy     # analyse the last recording again (e.g. with --mirror)

Feature code (extract_*, normalize_*, build_dynamic_feature_sequence) and quantize/dequantize are copied VERBATIM from
05_Fusion_Live_Test_v7.ipynb. The only change: interpolate_gaps uses numpy instead of pandas (pandas costs about 32 MB on the
Pi); it is checked for equality against the pandas version on random data in the test notes.
Frame preparation for files: --prep train = raw full-size frames, no flip (exactly how the training features were made);
--prep live = resize to width 480 -> BGR2RGB, WITHOUT the live app's mirror flip (add --mirror to flip). On 90 dataset clips the
mirror flip dropped dynamic top-1 from 0.98 to 0.88 (hand slots swap), so no-mirror is the default. Recorded frames use the live-style prep."""
import argparse, gc, json, sys, time, types
from pathlib import Path


def patch_xnnpack_threads(n):
    """MediaPipe's python solutions leave the XNNPACK thread count unset (= 1 thread). Set it on every CPU InferenceCalculator.
    Models, pre/post-processing and thresholds are untouched; on the Pi the landmarks were bit-identical (max diff 0.0) and
    3 threads was ~2.1x faster than the default (see bench_threads.py)."""
    from mediapipe.python import solution_base as sb
    from mediapipe.calculators.tensor import inference_calculator_pb2 as ic
    orig = sb.SolutionBase._modify_calculator_options

    def wrapped(self, cfg, params):
        orig(self, cfg, params)
        for node in cfg.node:
            if node.calculator in ('InferenceCalculatorCpu', 'InferenceCalculator'):
                node.options.Extensions[ic.InferenceCalculatorOptions.ext].delegate.xnnpack.num_threads = n
    sb.SolutionBase._modify_calculator_options = wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/dynamic_transformer_distilled_int8.tflite')
    ap.add_argument('--meta', default='metadata')
    ap.add_argument('--clip', nargs='*', default=[])
    ap.add_argument('--clip-dir', default=None)
    ap.add_argument('--per-class', type=int, default=1)
    ap.add_argument('--classes', default=None, help='comma-separated folder names to include')
    ap.add_argument('--prep', choices=['train', 'live'], default='live')
    ap.add_argument('--mirror', action='store_true', help="apply the live app mirror flip (measured WORSE for dynamic signs, see notes)")
    ap.add_argument('--record', type=float, default=0, help='record this many seconds from the Pi camera first')
    ap.add_argument('--replay', default=None, help='re-analyse an earlier recording instead of recording (path of the .npy; needs the .json next to it)')
    ap.add_argument('--rotate180', action='store_true')
    ap.add_argument('--af', choices=['continuous', 'manual', 'auto-once'], default='auto-once')
    ap.add_argument('--lens', type=float, default=1.0)
    ap.add_argument('--save-video', default=None, help='save the recorded frames as an .avi (for the laptop)')
    ap.add_argument('--pose-every', type=int, default=1, help='run Pose only on every N-th frame and hold its last value in between. Laptop test (135 test clips): N=2 no loss (0.807 vs 0.807), N=3 -1.4 pts, N=4 -6 pts. Default 1 = every frame')
    ap.add_argument('--no-pose', action='store_true', help='skip Pose (pose block = zeros). Only for speed experiments, NOT valid')
    ap.add_argument('--threads', type=int, default=3, help='XNNPACK threads for MediaPipe (0 = MediaPipe default of 1)')
    a = ap.parse_args()

    import numpy as np
    import cv2

    # ---------------- 1) record first, while memory is still free ----------------
    recorded = None
    if a.record > 0:
        from picamera2 import Picamera2
        from libcamera import controls, Transform
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={'size': (480, 270), 'format': 'RGB888'},
                                                     controls={'FrameRate': 30},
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
        for s in (3, 2, 1):
            print(f'recording in {s} ...', flush=True); time.sleep(1)
        print('>>> SIGN NOW', flush=True)
        # frames go to a lossless .npy on disk (not a RAM list): the detectors need that memory afterwards
        maxn = int(a.record * 40) + 10
        first = cam.capture_array('main')[:, :, :3]
        mm = np.lib.format.open_memmap('recorded_frames.npy', mode='w+', dtype=np.uint8, shape=(maxn,) + first.shape)
        mm[0] = first; n, t0 = 1, time.perf_counter()
        while time.perf_counter() - t0 < a.record and n < maxn:
            mm[n] = cam.capture_array('main')[:, :, :3]; n += 1
        dt = time.perf_counter() - t0
        cam.stop(); cam.close(); del cam
        mm.flush()
        print(f'recorded {n} frames {first.shape} in {dt:.1f} s = {n / dt:.1f} fps '
              f'(training clips are 30 fps; below ~25 fps the motion is under-sampled)  -> recorded_frames.npy')
        if a.save_video:
            vw = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*'MJPG'), n / dt, (first.shape[1], first.shape[0]))
            for i in range(n):
                vw.write(mm[i])
            vw.release(); print('saved', a.save_video)
        Path('recorded_frames.json').write_text(json.dumps({'n': n, 'fps': n / dt}))
        recorded = mm[:n]
        gc.collect()
    elif a.replay:
        n = json.loads(Path(a.replay).with_suffix('.json').read_text())['n']
        recorded = np.load(a.replay, mmap_mode='r')[:n]
        print(f'replaying {n} recorded frames from {a.replay}')

    # ---------------- 2) models ----------------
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
    label_to_idx = {v: int(k) for k, v in idx_to_label.items()}

    # The dynamic model is loaded AFTER Hands/Pose are finished and freed (phase 2 below): on the 416 MB Pi all three together got
    # the process killed at ~313 MB (exit code 137). DYNAMIC_MAX_LEN is read from the model's input shape at that point.
    DYNAMIC_MAX_LEN = None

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
        """numpy replacement for the pandas version (same result): linear inside gaps, nearest value at the edges."""
        n_frames = len(mask)
        if mask.sum() == 0 or mask.sum() == n_frames:
            return landmarks.copy()
        valid = np.flatnonzero(mask != 0)
        x = np.arange(n_frames)
        out_arr = np.empty(landmarks.shape, dtype=np.float64)
        for j in range(landmarks.shape[1]):
            out_arr[:, j] = np.interp(x, valid, landmarks[valid, j])      # clamps outside the valid range = ffill/bfill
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

    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.4, min_tracking_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0,
                                  min_detection_confidence=0.4, min_tracking_confidence=0.5)

    def extract(rgb_frames, truth, name):
        """Phase 1: Hands + Pose on every frame -> list of raw per-frame tuples (small). No model needed yet."""
        for d in (hands, pose):
            if hasattr(d, 'reset'):
                d.reset()
        buf, t0, p = [], time.perf_counter(), np.zeros(24)
        for i, rgb in enumerate(rgb_frames):
            right, left = extract_hands_lr(hands.process(rgb))
            if not a.no_pose and i % a.pose_every == 0:       # skipped frames keep the previous pose (hold)
                p = extract_pose_keypoints(pose.process(rgb))
            buf.append((right, left, p, 1.0 if np.any(right) else 0.0, 1.0 if np.any(left) else 0.0))
        t_feat = time.perf_counter() - t0
        print(f'extracted {name}: {len(buf)} frames in {t_feat:.1f} s', flush=True)
        return {'buf': buf, 'truth': truth, 'name': name, 't_feat': t_feat}

    def classify(rec):
        """Phase 2: the notebook's feature builder + the dynamic model. Returns True/False/None (hit) and prints one block."""
        buf, truth, name, t_feat = rec['buf'], rec['truth'], rec['name'], rec['t_feat']
        if not buf:
            print(f'{name}: no frames'); return None
        seq = build_dynamic_feature_sequence(buf)
        probs = predict_tflite(it, inp, out, seq)
        order = np.argsort(probs)[::-1][:3]
        r_pct = 100 * np.mean([f[3] for f in buf]); l_pct = 100 * np.mean([f[4] for f in buf])
        top = ' | '.join(f"{idx_to_label.get(str(int(i)))} {probs[i]:.2f}" for i in order)
        hit = None if truth is None else (idx_to_label.get(str(int(order[0]))) == truth)
        in3 = None if truth is None else (truth in [idx_to_label.get(str(int(i))) for i in order])
        mark = '' if hit is None else ('  OK' if hit else ('  (in top-3)' if in3 else '  MISS'))
        # the notebook's own gates (HAND_PRESENCE_MIN_FRACTION = 0.5, DYNAMIC_CONF_FLOOR = 0.4): without hands in the frames
        # the model still answers with a confident-looking number, which means nothing
        presence = float(np.mean([(f[3] > 0 or f[4] > 0) for f in buf]))
        if presence < 0.2:
            mark += f'   <<< NO HANDS (visible in {presence:.0%} of frames): the answer above is meaningless, ignore it'
        elif presence < 0.5:
            mark += f"   <<< low hand presence ({presence:.0%}); the notebook's live app (floor 50%) would discard this, but such clips are often still right"
        if probs[order[0]] < 0.4:
            mark += '   <<< confidence below 0.4 (the notebook would reject)'
        print(f"{name:34s} truth={truth}  frames={len(buf):3d} (model sees {min(len(buf), DYNAMIC_MAX_LEN)}) "
              f"hand-detect R {r_pct:3.0f}% L {l_pct:3.0f}%  {t_feat:5.1f}s  ->  {top}{mark}", flush=True)
        if probs[order[0]] > 0 and presence >= 0.2:
            print(f"    best: {idx_to_label.get(str(int(order[0])))} [{idx_to_bangla.get(str(int(order[0])), '?')}]")
        return hit

    def peak_mb():
        try:
            for line in open('/proc/self/status'):
                if line.startswith('VmHWM'):
                    return int(line.split()[1]) / 1024
        except OSError:
            return float('nan')

    def prep_file(path):
        cap = cv2.VideoCapture(str(path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if a.prep == 'train':
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                if a.mirror:
                    frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                yield cv2.cvtColor(cv2.resize(frame, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
        cap.release()

    jobs = [(Path(c), Path(c).parent.name if Path(c).parent.name in label_to_idx else None) for c in a.clip]
    if a.clip_dir:
        want = set(a.classes.split(',')) if a.classes else None
        for d in sorted(p for p in Path(a.clip_dir).iterdir() if p.is_dir()):
            if (want and d.name not in want) or d.name not in label_to_idx:
                continue
            jobs += [(f, d.name) for f in sorted(d.glob('*.mp4'))[:a.per_class]]

    records = []
    if recorded is not None:
        def rec_frames():
            for f in recorded:
                bgr = np.array(f)
                if a.mirror:
                    bgr = cv2.flip(bgr, 1)
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        records.append(extract(rec_frames(), None, 'recorded'))
    for path, truth in jobs:
        records.append(extract(prep_file(path), truth, path.name))

    # ---- phase 2: free the detectors, THEN load the dynamic model ----
    print(f'detectors done (peak so far {peak_mb():.0f} MB); freeing them and loading the dynamic model ...', flush=True)
    for d in (hands, pose):
        d.close()
    del hands, pose
    gc.collect()
    it = Interpreter(model_path=a.model); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    DYNAMIC_MAX_LEN = inp['shape'][1]

    hits = []
    for rec in records:
        h = classify(rec)
        if h is not None:
            hits.append(h)
    print(f'peak memory of this process: {peak_mb():.0f} MB')
    if hits:
        print(f'\ntop-1 {sum(hits)}/{len(hits)} = {sum(hits) / len(hits):.2f}   (prep={a.prep}'
              f'{", mirror" if a.mirror else ", no mirror"})')


if __name__ == '__main__':
    main()
