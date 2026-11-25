"""Build landmark traces (what a phone client would feed the router) from dataset clips with the MediaPipe Tasks API (VIDEO mode),
run the Python reference recognizer on them with the real classifiers, and save everything the JavaScript port is compared against.

  python make_traces.py <out.json> <n_dynamic_clips> [--score]

Trace = [static hold x20] + [dynamic clip] + [static hold x20]; frame time = index / 30 s. Tasks hand labels are swapped into the
legacy slots (Tasks 'Left' -> right slot)."""
import sys, json, types, random, glob, os
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from ai_edge_litert.interpreter import Interpreter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import ref_recognizer as R

ROOT = 'C:/Projects/copy-capstone/'
OUT, N = sys.argv[1], int(sys.argv[2]); SCORE = '--score' in sys.argv
TASKS = 'C:/Users/tamto/AppData/Local/Temp/claude/c--Projects-Capstone/4a5ce22c-c480-4120-b6d3-e6808ef5e49d/scratchpad/tasks_models/'
dyn_l = json.load(open(ROOT + 'metadata/dynamic_index_to_label.json', encoding='utf-8')); sta_l = json.load(open(ROOT + 'metadata/static_index_to_label.json', encoding='utf-8'))
dyn_b = json.load(open(ROOT + 'metadata/dynamic_index_to_bangla.json', encoding='utf-8')); sta_b = json.load(open(ROOT + 'metadata/static_index_to_bangla.json', encoding='utf-8'))
dyn_names = {int(k): v for k, v in dyn_b.items()}; sta_names = {int(k): v for k, v in sta_b.items()}
ms = Interpreter(model_path=ROOT + 'models/tflite/static_mlp_dynamic_range.tflite'); ms.allocate_tensors(); si, so = ms.get_input_details()[0], ms.get_output_details()[0]
md = Interpreter(model_path=ROOT + 'models/tflite/dynamic_transformer_distilled_dynamic_range.tflite'); md.allocate_tensors(); di, do = md.get_input_details()[0], md.get_output_details()[0]
calls = {'static': [], 'dynamic': []}


def cls_static(x):
    ms.set_tensor(si['index'], x.astype(np.float32)); ms.invoke(); p = ms.get_tensor(so['index'])[0].astype(np.float64)
    calls['static'].append({'feat': x.ravel().tolist(), 'probs': p.tolist()}); return p


def cls_dynamic(x):
    md.set_tensor(di['index'], x.astype(np.float32)); md.invoke(); p = md.get_tensor(do['index'])[0].astype(np.float64)
    calls['dynamic'].append({'seq': x.ravel().tolist(), 'probs': p.tolist()}); return p


BO = mpt.BaseOptions
def hand_opts(mode): return vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=mode, num_hands=2,
                                                          min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
def pose_opts(mode): return vision.PoseLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'pose_landmarker_lite.task', 'rb').read()), running_mode=mode,
                                                          min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)


def slots(H, P):
    right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
    for lm, hd in zip(H.hand_landmarks, H.handedness):
        c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
        if hd[0].category_name == 'Left': right = c           # swap: Tasks 'Left' == legacy 'Right'
        else: left = c
    if P.pose_landmarks:
        pose = np.array([[q.x, q.y, q.z, q.visibility] for q in P.pose_landmarks[0]])[11:17].flatten()
    return right, left, pose


def frames_of_clip(path):
    hl = vision.HandLandmarker.create_from_options(hand_opts(vision.RunningMode.VIDEO)); pl = vision.PoseLandmarker.create_from_options(pose_opts(vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(path); out = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; rgb = cv2.cvtColor(cv2.resize(f, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)); ts = int(i * 33.333); i += 1
        out.append(slots(hl.detect_for_video(im, ts), pl.detect_for_video(im, ts)))
    hl.close(); pl.close(); return out


def static_hold(path, n=20):
    hl = vision.HandLandmarker.create_from_options(hand_opts(vision.RunningMode.IMAGE)); pl = vision.PoseLandmarker.create_from_options(pose_opts(vision.RunningMode.IMAGE))
    bgr = cv2.imread(path); h, w = bgr.shape[:2]; rgb = cv2.cvtColor(cv2.resize(bgr, (480, int(h * 480 / w))), cv2.COLOR_BGR2RGB)
    im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)); fr = slots(hl.detect(im), pl.detect(im)); hl.close(); pl.close()
    return [fr] * n


import csv
rows = [r for r in csv.DictReader(open(ROOT + 'manifests/dynamic/test.csv', encoding='utf-8')) if r['valid'] == 'True']
by = {}
for r in rows: by.setdefault(r['word'], []).append(r)
rng = random.Random(21); words = sorted(by); rng.shuffle(words)
jobs = [(w, rng.choice(by[w])['filepath']) for w in words[:N]]
statics = ['opekhha_koro', 'kharap', 'tupi', 'khaoa']
traces = []
for k, (word, fp) in enumerate(jobs):
    sw = statics[k % len(statics)]
    simg = sorted(glob.glob(ROOT + f'datasets/static_raw2/{sw}/*'))[0]
    mid = frames_of_clip(ROOT + fp)
    if '--pad-self' in sys.argv:       # natural padding: hold the clip's own first / last frame still (no artificial jump to another image)
        pre, post = [mid[0]] * 10, [mid[-1]] * 15
    else:
        pre, post = static_hold(simg), static_hold(simg)
    frames = pre + mid + post
    rec = R.Recognizer(cls_static, cls_dynamic, sta_names, dyn_names)
    calls['static'].clear(); calls['dynamic'].clear()
    events = []
    for i, (right, left, pose) in enumerate(frames):
        for ev in rec.process(right, left, pose, i / 30.0): events.append(list(ev))
    # baseline without the router: the whole clip (all frames, masks from detection) classified at once
    seq_all = R.build_dynamic_feature_sequence([(r, l, p, 1.0 if np.any(r) else 0.0, 1.0 if np.any(l) else 0.0) for (r, l, p) in mid])
    md.set_tensor(di['index'], seq_all.astype(np.float32)); md.invoke(); clip_top1 = int(np.argmax(md.get_tensor(do['index'])[0]))
    traces.append({'clip_top1': dyn_l[str(clip_top1)], 'truth_dynamic': word, 'truth_static': sw, 'n_pre': len(pre), 'n_mid': len(mid),
                   'names_static': {str(k): v for k, v in sta_names.items()}, 'names_dynamic': {str(k): v for k, v in dyn_names.items()},
                   'frames': [{'t': i / 30.0, 'right': r.tolist(), 'left': l.tolist(), 'pose': p.tolist()} for i, (r, l, p) in enumerate(frames)],
                   'events': events, 'calls': {'static': list(calls['static']), 'dynamic': list(calls['dynamic'])}})
    ev_txt = ', '.join(f"{'S' if e[0] == 'static' else 'D'}:{(sta_l if e[0] == 'static' else dyn_l)[str(e[1])]}({e[2]:.2f})@{e[3]}" for e in events)
    print(f'{k:2d} truth dynamic={word:10s} static={sw:13s} frames={len(frames)} (clip {len(mid)}) calls s/d={len(calls["static"])}/{len(calls["dynamic"])} | events: {ev_txt}', flush=True)
json.dump(traces, open(OUT, 'w'))
if SCORE:
    hit = sum(any(e[0] == 'dynamic' and dyn_l[str(e[1])] == t['truth_dynamic'] for e in t['events']) for t in traces)
    clip_hit = sum(t['clip_top1'] == t['truth_dynamic'] for t in traces)
    dyn_ev = [(t, e) for t in traces for e in t['events'] if e[0] == 'dynamic']
    wrong_dyn = sum(dyn_l[str(e[1])] != t['truth_dynamic'] for t, e in dyn_ev)
    st_in_clip = sum(1 for t in traces for e in t['events'] if e[0] == 'static' and t['n_pre'] < e[3] <= t['n_pre'] + t['n_mid'])
    st_pre_ok = sum(any(e[0] == 'static' and e[3] <= t['n_pre'] and sta_l[str(e[1])] == t['truth_static'] for e in t['events']) for t in traces)
    silent = sum(not any(e[0] == 'dynamic' for e in t['events']) for t in traces)
    print(f'clips: {len(traces)} | whole-clip classification (no router) correct: {clip_hit}/{len(traces)}')
    print(f'through the router: truth word announced in {hit}/{len(traces)} clips | clips with NO dynamic announcement: {silent} | '
          f'dynamic announcements: {len(dyn_ev)} of which wrong: {wrong_dyn} | static confirmations DURING the dynamic clip (false): {st_in_clip} | '
          f'static hold (before the sign) confirmed correctly: {st_pre_ok}/{len(traces)}')
print('saved', OUT)
