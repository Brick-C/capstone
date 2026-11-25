"""Negative-test material from the 45 static-sign images: a hand held (nearly) still, as the Pi camera + JPEG stream would show it.
Each image becomes a 3 s stream at 30 fps: per-frame sensor-like Gaussian pixel noise, JPEG q80 at 640 px wide (the stream's format), optionally slow
random-walk 'sway' of the picture (up to a few pixels); MediaPipe Tasks VIDEO mode then gives realistic landmark jitter and detection dropouts.
python build_idle.py <out.pkl> [noise_seed] [image_index]"""
import sys, os, glob, pickle, types
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = 'C:/Projects/copy-capstone/'; TASKS = os.path.join(HERE, '..', 'assets') + '/'
BO = mpt.BaseOptions
hopt = vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                    min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
out = []
for d in sorted(os.listdir(ROOT + 'datasets/static_raw2')):
    p = sorted(glob.glob(ROOT + f'datasets/static_raw2/{d}/*'))[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
    bgr = cv2.imread(p); h, w = bgr.shape[:2]; base = cv2.resize(bgr, (640, int(round(h * 640 / w))))
    for variant, sway in (('noise', 0.0), ('sway', 0.35)):
        hl = vision.HandLandmarker.create_from_options(hopt); R_, L_ = [], []; off = np.zeros(2)
        for i in range(90):
            img = base.astype(np.float32) + rng.normal(0, 4.0, base.shape)
            if sway:
                off = np.clip(off + rng.normal(0, sway, 2), -3, 3); img = cv2.warpAffine(img, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            ok, enc = cv2.imencode('.jpg', np.clip(img, 0, 255).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 80]); dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)))
            H = hl.detect_for_video(im, int(i * 33.333)); right, left = np.zeros(63), np.zeros(63)
            for lm, hd in zip(H.hand_landmarks, H.handedness):
                c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
                if hd[0].category_name == 'Left': right = c
                else: left = c
            R_.append(right); L_.append(left)
        hl.close()
        R_, L_ = np.array(R_, np.float32), np.array(L_, np.float32)
        out.append({'word': d, 'variant': variant, 'fps': 30.0, 'right': R_, 'left': L_, 'pose': np.zeros((90, 24), np.float32)})
    print(d, 'detected in', f"{np.mean([(np.any(a) or np.any(b)) for a, b in zip(out[-1]['right'], out[-1]['left'])]):.0%} of frames (sway)", flush=True)
pickle.dump(out, open(sys.argv[1], 'wb')); print('saved', len(out), 'sequences')
