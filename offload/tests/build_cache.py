"""Cache per-frame landmarks (MediaPipe Tasks VIDEO mode, 480-wide frames, Tasks 'Left' -> right slot) for sampled dataset clips, so the router can be
developed and scored offline without re-running the detectors.   python build_cache.py <split> <clips_per_word> <seed> <out.pkl> [--width W] [--jpeg Q] [--like other.pkl]
  --width W   resize frames to W pixels wide (default 480);  --jpeg Q   JPEG-encode at quality Q and decode before detection (the Pi stream's format)
  --like f    use exactly the clips (same order) of an existing cache instead of sampling"""
import sys, os, csv, random, pickle, types
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = 'C:/Projects/copy-capstone/'; TASKS = os.path.join(HERE, '..', 'assets') + '/'
split, per, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
opt = lambda name, cast, default: cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
WIDTH, JPEG, LIKE = opt('--width', int, 480), opt('--jpeg', int, 0), opt('--like', str, '')
rows = [r for r in csv.DictReader(open(ROOT + f'manifests/dynamic/{split}.csv', encoding='utf-8')) if r['valid'] == 'True']
by = {}
for r in rows: by.setdefault(r['word'], []).append(r)
rng = random.Random(seed); jobs = []
if per == 0:      # the 45 clips of the whole-clip baseline in make_traces.py (Random(21): shuffled word order, one clip per word); seed must be 21
    words = sorted(by); rng.shuffle(words); jobs = [rng.choice(by[w]) for w in words]
else:
    for w in sorted(by): jobs += rng.sample(by[w], min(per, len(by[w])))
if LIKE:
    keep = {c['file']: k for k, c in enumerate(pickle.load(open(LIKE, 'rb')))}; byfile = {r['filepath']: r for r in rows}
    jobs = [byfile[f] for f in sorted(keep, key=keep.get)]
BO = mpt.BaseOptions
hopt = vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                    min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
popt = vision.PoseLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'pose_landmarker_lite.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO,
                                    min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
clips = []
for n, r in enumerate(jobs):
    hl = vision.HandLandmarker.create_from_options(hopt); pl = vision.PoseLandmarker.create_from_options(popt)
    cap = cv2.VideoCapture(ROOT + r['filepath']); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; R_, L_, P_ = [], [], []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; f = cv2.resize(f, (WIDTH, int(h * WIDTH / w)))
        if JPEG: f = cv2.imdecode(cv2.imencode('.jpg', f, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG])[1], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)); ts = int(i * 1000 / fps); i += 1
        H, P = hl.detect_for_video(im, ts), pl.detect_for_video(im, ts)
        right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
        for lm, hd in zip(H.hand_landmarks, H.handedness):
            c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
            if hd[0].category_name == 'Left': right = c
            else: left = c
        if P.pose_landmarks: pose = np.array([[q.x, q.y, q.z, q.visibility] for q in P.pose_landmarks[0]])[11:17].flatten()
        R_.append(right); L_.append(left); P_.append(pose)
    cap.release(); hl.close(); pl.close()
    clips.append({'word': r['word'], 'file': r['filepath'], 'signer': r['signer_id'], 'fps': fps, 'right': np.array(R_, np.float32), 'left': np.array(L_, np.float32), 'pose': np.array(P_, np.float32)})
    if (n + 1) % 30 == 0: print(split, n + 1, '/', len(jobs), flush=True)
pickle.dump(clips, open(out, 'wb')); print('saved', out, len(clips), 'clips')
