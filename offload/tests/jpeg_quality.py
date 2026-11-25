"""How much does the Pi's JPEG stream cost in accuracy? Whole-clip classification (no router) of 45 test clips (1 per word) at 640x360,
frames passed through JPEG at several qualities (and raw), MediaPipe Tasks VIDEO mode, dynamic_range model. Also mean JPEG size."""
import sys, json, types, random, csv
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from ai_edge_litert.interpreter import Interpreter
import os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import ref_recognizer as R
ROOT = 'C:/Projects/copy-capstone/'; TASKS = os.path.join(HERE, '..', 'assets') + '/'
dyn_l = json.load(open(ROOT + 'metadata/dynamic_index_to_label.json', encoding='utf-8'))
md = Interpreter(model_path=ROOT + 'models/tflite/dynamic_transformer_distilled_dynamic_range.tflite'); md.allocate_tensors(); di, do = md.get_input_details()[0], md.get_output_details()[0]
BO = mpt.BaseOptions
hopt = vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
popt = vision.PoseLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'pose_landmarker_lite.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
rows = [r for r in csv.DictReader(open(ROOT + 'manifests/dynamic/test.csv', encoding='utf-8')) if r['valid'] == 'True']
by = {}
for r in rows: by.setdefault(r['word'], []).append(r)
rng = random.Random(8); jobs = [(w, rng.choice(by[w])['filepath']) for w in sorted(by)]
settings = [None, 90, 80, 70, 50]
hits = {q: 0 for q in settings}; sizes = {q: [] for q in settings}
for n, (w, fp) in enumerate(jobs):
    cap = cv2.VideoCapture(ROOT + fp); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.resize(f, (640, 360)))
    cap.release()
    for q in settings:
        hl = vision.HandLandmarker.create_from_options(hopt); pl = vision.PoseLandmarker.create_from_options(popt); buf = []
        for i, f in enumerate(fr):
            if q is not None:
                ok, enc = cv2.imencode('.jpg', f, [int(cv2.IMWRITE_JPEG_QUALITY), q]); sizes[q].append(len(enc)); f = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))); ts = int(i * 33.333)
            H, P = hl.detect_for_video(im, ts), pl.detect_for_video(im, ts)
            right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
            for lm, hd in zip(H.hand_landmarks, H.handedness):
                c = np.array([[x.x, x.y, x.z] for x in lm]).flatten()
                if hd[0].category_name == 'Left': right = c
                else: left = c
            if P.pose_landmarks: pose = np.array([[x.x, x.y, x.z, x.visibility] for x in P.pose_landmarks[0]])[11:17].flatten()
            buf.append((right, left, pose, 1.0 if np.any(right) else 0.0, 1.0 if np.any(left) else 0.0))
        hl.close(); pl.close()
        x = R.build_dynamic_feature_sequence(buf); md.set_tensor(di['index'], x.astype(np.float32)); md.invoke()
        hits[q] += int(dyn_l[str(int(np.argmax(md.get_tensor(do['index'])[0])))] == w)
    if (n + 1) % 15 == 0: print(n + 1, '/', len(jobs), {str(k): v for k, v in hits.items()}, flush=True)
print('RESULT whole-clip top-1 at 640x360 (45 test clips):')
for q in settings:
    print(f"  JPEG q={q if q else 'none (raw)':>10} : {hits[q]}/{len(jobs)} = {hits[q] / len(jobs):.3f}" + (f"   mean {np.mean(sizes[q]) / 1024:.1f} KB/frame = {np.mean(sizes[q]) * 30 / 1e6 * 8:.1f} Mbit/s at 30 fps" if q else ''))
