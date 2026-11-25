"""Three questions about the router, on the same 45 test clips (one per word, natural padding), no phone involved:
 A. Does the legacy MediaPipe path (what your notebook uses) behave differently from the Tasks path (what the browser uses)?
    -> motion statistics + router outcomes from legacy landmarks vs Tasks landmarks of the SAME frames.
 B. How sensitive is the router to frame rate? -> the same clips with every k-th frame (k = 1, 2, 3, 5), frame times kept real.
 C. What does the dynamic model say about a hand held perfectly still (the 'poribar' sink)? -> still-hand sequences from static images.
"""
import sys, os, json, types, random, csv, glob, collections
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from ai_edge_litert.interpreter import Interpreter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import ref_recognizer as R

ROOT = 'C:/Projects/copy-capstone/'; TASKS = os.path.join(HERE, '..', 'assets') + '/'
dyn_l = json.load(open(ROOT + 'metadata/dynamic_index_to_label.json', encoding='utf-8')); sta_l = json.load(open(ROOT + 'metadata/static_index_to_label.json', encoding='utf-8'))
dyn_n = {int(k): v for k, v in json.load(open(ROOT + 'metadata/dynamic_index_to_bangla.json', encoding='utf-8')).items()}
sta_n = {int(k): v for k, v in json.load(open(ROOT + 'metadata/static_index_to_bangla.json', encoding='utf-8')).items()}
ms = Interpreter(model_path=ROOT + 'models/tflite/static_mlp_dynamic_range.tflite'); ms.allocate_tensors(); si, so = ms.get_input_details()[0], ms.get_output_details()[0]
md = Interpreter(model_path=ROOT + 'models/tflite/dynamic_transformer_distilled_dynamic_range.tflite'); md.allocate_tensors(); di, do = md.get_input_details()[0], md.get_output_details()[0]
def cls_s(x): ms.set_tensor(si['index'], x.astype(np.float32)); ms.invoke(); return ms.get_tensor(so['index'])[0].astype(np.float64)
def cls_d(x): md.set_tensor(di['index'], x.astype(np.float32)); md.invoke(); return md.get_tensor(do['index'])[0].astype(np.float64)

rows = [r for r in csv.DictReader(open(ROOT + 'manifests/dynamic/test.csv', encoding='utf-8')) if r['valid'] == 'True']
by = {}
for r in rows: by.setdefault(r['word'], []).append(r)
rng = random.Random(21); words = sorted(by); rng.shuffle(words); jobs = [(w, rng.choice(by[w])['filepath']) for w in words[:45]]

BO = mpt.BaseOptions
hopt = lambda: vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
popt = lambda: vision.PoseLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'pose_landmarker_lite.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
legacy_h = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.4, min_tracking_confidence=0.5)
legacy_p = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0, min_detection_confidence=0.4, min_tracking_confidence=0.5)


def read_frames(path):
    cap = cv2.VideoCapture(path); out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; out.append(cv2.cvtColor(cv2.resize(f, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB))
    cap.release(); return out


def legacy_slots(frames):
    legacy_h.reset(); legacy_p.reset(); out = []
    for rgb in frames:
        H, P = legacy_h.process(rgb), legacy_p.process(rgb)
        right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
        if H.multi_hand_landmarks and H.multi_handedness:
            for lm, hd in zip(H.multi_hand_landmarks, H.multi_handedness):
                c = np.array([[q.x, q.y, q.z] for q in lm.landmark]).flatten()
                if hd.classification[0].label == 'Right': right = c
                else: left = c
        if P.pose_landmarks: pose = np.array([[q.x, q.y, q.z, q.visibility] for q in P.pose_landmarks.landmark])[11:17].flatten()
        out.append((right, left, pose))
    return out


def tasks_slots(frames):
    hl = vision.HandLandmarker.create_from_options(hopt()); pl = vision.PoseLandmarker.create_from_options(popt()); out = []
    for i, rgb in enumerate(frames):
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)); ts = int(i * 33.333)
        H, P = hl.detect_for_video(im, ts), pl.detect_for_video(im, ts)
        right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
        for lm, hd in zip(H.hand_landmarks, H.handedness):
            c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
            if hd[0].category_name == 'Left': right = c
            else: left = c
        if P.pose_landmarks: pose = np.array([[q.x, q.y, q.z, q.visibility] for q in P.pose_landmarks[0]])[11:17].flatten()
        out.append((right, left, pose))
    hl.close(); pl.close(); return out


def motion_series(slots):
    hist = collections.deque(maxlen=R.MOTION_WINDOW); sc = []
    for r_, l_, p_ in slots:
        hist.append(R.motion_reference_point(np.asarray(r_), np.asarray(l_), np.asarray(p_))); sc.append(R.motion_score(hist))
    return np.array(sc)


def run_router(slots, step, fps=30.0):
    """pad with the clip's own first/last frame held still (10 and 15 frames at the ORIGINAL rate), keep every `step`-th frame, real timestamps"""
    pre, post = [slots[0]] * 10, [slots[-1]] * 15
    allf = pre + list(slots) + post
    rec = R.Recognizer(cls_s, cls_d, sta_n, dyn_n); ev = []
    for n, i in enumerate(range(0, len(allf), step)):
        r_, l_, p_ = allf[i]
        for e in rec.process(r_, l_, p_, i / fps): ev.append((e[0], e[1]))
    return ev


def score(evs_by_clip):
    hit = sum(any(k == 'dynamic' and dyn_l[str(i)] == w for k, i in ev) for (w, _), ev in zip(jobs, evs_by_clip))
    none = sum(not any(k == 'dynamic' for k, _ in ev) for ev in evs_by_clip)
    dyn = [(w, i) for (w, _), ev in zip(jobs, evs_by_clip) for k, i in ev if k == 'dynamic']
    wrong = sum(dyn_l[str(i)] != w for w, i in dyn)
    sink = collections.Counter(dyn_l[str(i)] for w, i in dyn if dyn_l[str(i)] != w).most_common(4)
    stat = sum(1 for ev in evs_by_clip for k, _ in ev if k == 'static')
    return hit, none, len(dyn), wrong, stat, sink


print('extracting legacy and Tasks landmarks for 45 clips ...', flush=True)
LEG, TSK, MOT_L, MOT_T = [], [], [], []
for n, (w, fp) in enumerate(jobs):
    fr = read_frames(ROOT + fp); a, b = legacy_slots(fr), tasks_slots(fr); LEG.append(a); TSK.append(b)
    MOT_L.append(motion_series(a)); MOT_T.append(motion_series(b))
    if (n + 1) % 15 == 0: print(n + 1, '/ 45', flush=True)

print('\nA. LEGACY (notebook) vs TASKS (browser) landmarks on the same 45 clips, same router, 30 fps')
for name, S_, M_ in (('legacy', LEG, MOT_L), ('tasks ', TSK, MOT_T)):
    allm = np.concatenate(M_); evs = [run_router(s, 1) for s in S_]; hit, none, nd, wr, st, sink = score(evs)
    print(f"  {name}: motion score per frame median {np.median(allm):.4f} p90 {np.percentile(allm, 90):.4f} | frames flagged moving (>{R.MOTION_THRESHOLD}): {np.mean(allm > R.MOTION_THRESHOLD):.1%} | "
          f"truth announced {hit}/45, clips with no dynamic announcement {none}, dynamic announcements {nd} (wrong {wr}), static confirmations {st}, most common wrong words {sink}")
a_, b_ = np.concatenate(MOT_L), np.concatenate(MOT_T)
print(f"  frame-by-frame: tasks motion score > legacy in {np.mean(b_ > a_):.1%} of frames; mean ratio tasks/legacy {np.mean(b_[a_ > 1e-4] / a_[a_ > 1e-4]):.2f}")

print('\nB. router vs frame rate (tasks landmarks, every k-th frame, real timestamps)')
for k in (1, 2, 3, 5):
    evs = [run_router(s, k) for s in TSK]; hit, none, nd, wr, st, sink = score(evs)
    mm = np.concatenate([motion_series(s[::k]) for s in TSK])
    print(f"  {30 // k:2d} fps (k={k}): frames flagged moving {np.mean(mm > R.MOTION_THRESHOLD):.1%} | truth announced {hit}/45 | no announcement {none} | dynamic announcements {nd} (wrong {wr}) | static confirmations {st}")

print('\nC. dynamic model on a hand held perfectly still (static image landmarks repeated 30 frames, with and without small jitter)')
hl = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
res0, res1 = collections.Counter(), collections.Counter(); conf0, conf1 = [], []
imgs = [sorted(glob.glob(ROOT + f'datasets/static_raw2/{d}/*'))[0] for d in sorted(os.listdir(ROOT + 'datasets/static_raw2'))]
rs = np.random.default_rng(0)
for p in imgs:
    bgr = cv2.imread(p); h, w = bgr.shape[:2]; rgb = cv2.cvtColor(cv2.resize(bgr, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
    H = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    right = left = None
    for lm, hd in zip(H.hand_landmarks, H.handedness):
        c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
        if hd[0].category_name == 'Left': right = c
        else: left = c
    if right is None and left is None: continue
    for jit, cnt, cf in ((0.0, res0, conf0), (0.002, res1, conf1)):
        buf = []
        for _ in range(30):
            r_ = right + rs.normal(0, jit, 63) if right is not None else np.zeros(63); l_ = left + rs.normal(0, jit, 63) if left is not None else np.zeros(63)
            buf.append((r_, l_, np.zeros(24), 1.0 if right is not None else 0.0, 1.0 if left is not None else 0.0))
        pr = cls_d(R.build_dynamic_feature_sequence(buf)); cnt[dyn_l[str(int(np.argmax(pr)))]] += 1; cf.append(float(pr.max()))
print(f"  {sum(res0.values())} still hands: no jitter -> {res0.most_common(5)} (median confidence {np.median(conf0):.2f}); jitter 0.002 -> {res1.most_common(5)} (median confidence {np.median(conf1):.2f})")
