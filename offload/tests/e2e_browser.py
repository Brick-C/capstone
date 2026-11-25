"""End-to-end check of Option B on the laptop, with no phone and no Pi:
   JPEG frames (q80, 640x360) -> pi_web_server.py (--source-dir, timestamps at 30 fps, delivered slowly) -> /stream -> the real web client in
   headless Chrome (MediaPipe wasm + router + LiteRT) -> announced words, audio requests and POST /word,
compared with the Python reference recognizer run on the SAME JPEG bytes.

  python e2e_browser.py <n_clips> [--speed 0.2] [--router new|old] [--pad-self] [--query "gpu=1"] [--pi-speaker]
  --pi-speaker: the server runs with --speaker (aplay replaced by a logger, serve_fake_aplay.py); checks that the Pi plays exactly the announced
                clips in order, that the page mutes itself and that it requests no audio
"""
import sys, os, json, time, glob, csv, subprocess, types, threading
for n in ('matplotlib', 'matplotlib.pyplot'): sys.modules[n] = types.ModuleType(n)
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from ai_edge_litert.interpreter import Interpreter
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__)); OFF = os.path.dirname(HERE)
sys.path.insert(0, OFF)
import ref_recognizer as R
import router2 as R2

ROOT = 'C:/Projects/copy-capstone/'
ROUTER = sys.argv[sys.argv.index('--router') + 1] if '--router' in sys.argv else 'new'          # 'new' = router2 (TUNED), 'old' = the notebook's router
assert ROUTER in ('new', 'old')
PAD_SELF = '--pad-self' in sys.argv
PI_SPEAKER = '--pi-speaker' in sys.argv
QUERY = (sys.argv[sys.argv.index('--query') + 1] if '--query' in sys.argv else '') + ('&router=old' if ROUTER == 'old' else '')


def make_router():
    return R.Recognizer(cls_static, cls_dynamic, sta_names, dyn_names) if ROUTER == 'old' else R2.Router2(cls_static, cls_dynamic, sta_names, dyn_names, **R2.TUNED)


N = int(sys.argv[1]); SPEED = float(sys.argv[sys.argv.index('--speed') + 1]) if '--speed' in sys.argv else 0.2
TASKS = os.path.join(OFF, 'assets') + '/'
WORK = os.path.join(HERE, '_e2e'); os.makedirs(WORK, exist_ok=True)
dyn_l = json.load(open(ROOT + 'metadata/dynamic_index_to_label.json', encoding='utf-8')); sta_l = json.load(open(ROOT + 'metadata/static_index_to_label.json', encoding='utf-8'))
dyn_b = json.load(open(ROOT + 'metadata/dynamic_index_to_bangla.json', encoding='utf-8')); sta_b = json.load(open(ROOT + 'metadata/static_index_to_bangla.json', encoding='utf-8'))
sta_names = {int(k): v for k, v in sta_b.items()}; dyn_names = {int(k): v for k, v in dyn_b.items()}
ms = Interpreter(model_path=ROOT + 'models/tflite/static_mlp_dynamic_range.tflite'); ms.allocate_tensors(); si, so = ms.get_input_details()[0], ms.get_output_details()[0]
md = Interpreter(model_path=ROOT + 'models/tflite/dynamic_transformer_distilled_dynamic_range.tflite'); md.allocate_tensors(); di, do = md.get_input_details()[0], md.get_output_details()[0]


def cls_static(x):
    ms.set_tensor(si['index'], x.astype(np.float32)); ms.invoke(); return ms.get_tensor(so['index'])[0].astype(np.float64)


def cls_dynamic(x):
    md.set_tensor(di['index'], x.astype(np.float32)); md.invoke(); return md.get_tensor(do['index'])[0].astype(np.float64)


BO = mpt.BaseOptions
hopt = lambda: vision.HandLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'hand_landmarker.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
popt = lambda: vision.PoseLandmarkerOptions(base_options=BO(model_asset_buffer=open(TASKS + 'pose_landmarker_lite.task', 'rb').read()), running_mode=vision.RunningMode.VIDEO,
                                            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)


def letterbox(img, W=640, H=360):
    h, w = img.shape[:2]; s = min(W / w, H / h); nw, nh = int(round(w * s)), int(round(h * s))
    out = np.zeros((H, W, 3), np.uint8); r = cv2.resize(img, (nw, nh)); y0, x0 = (H - nh) // 2, (W - nw) // 2; out[y0:y0 + nh, x0:x0 + nw] = r; return out


def build_frames(clip, static_img, outdir):
    os.makedirs(outdir, exist_ok=True)
    for f in glob.glob(outdir + '/*.jpg'): os.remove(f)
    hold = letterbox(cv2.imread(static_img)); frames = []
    cap = cv2.VideoCapture(clip)
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(f, (640, 360)))
    cap.release()
    if PAD_SELF:       # natural padding: hold the clip's own first / last frame (no jump to an unrelated picture)
        frames = [frames[0]] * 20 + frames + [frames[-1]] * 20
    else:
        frames = [hold] * 20 + frames + [hold] * 20
    for i, f in enumerate(frames): cv2.imwrite(f'{outdir}/f{i:04d}.jpg', f, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return len(frames)


def python_reference(outdir):
    hl = vision.HandLandmarker.create_from_options(hopt()); pl = vision.PoseLandmarker.create_from_options(popt())
    rec = make_router(); events = []; slots = []
    for i, f in enumerate(sorted(glob.glob(outdir + '/*.jpg'))):
        rgb = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)); ts = int(round(i * 1e6 / 30) // 1000)
        H, P = hl.detect_for_video(im, ts), pl.detect_for_video(im, ts)
        right, left, pose = np.zeros(63), np.zeros(63), np.zeros(24)
        for lm, hd in zip(H.hand_landmarks, H.handedness):
            c = np.array([[q.x, q.y, q.z] for q in lm]).flatten()
            if hd[0].category_name == 'Left': right = c
            else: left = c
        if P.pose_landmarks: pose = np.array([[q.x, q.y, q.z, q.visibility] for q in P.pose_landmarks[0]])[11:17].flatten()
        slots.append((right, left, pose))
        for ev in rec.process(right, left, pose, i / 30.0): events.append(ev)
    hl.close(); pl.close(); return events, slots


# ---- choose clips ----
rows = [r for r in csv.DictReader(open(ROOT + 'manifests/dynamic/test.csv', encoding='utf-8')) if r['valid'] == 'True']
by = {}
for r in rows: by.setdefault(r['word'], []).append(r)
words = ['bhai', 'debor', 'anarosh', 'dulavai', 'cake', 'aam', 'fol', 'khala', 'maa', 'chal', 'dim', 'putro'][:N]
statics = ['opekhha_koro', 'kharap', 'tupi', 'khaoa']
summary, spk = [], []
with sync_playwright() as pw:
    br = pw.chromium.launch(channel='chrome', headless=True)
    for k, w in enumerate(words):
        clip = ROOT + by[w][0]['filepath']; simg = sorted(glob.glob(ROOT + f'datasets/static_raw2/{statics[k % 4]}/*'))[0]
        outdir = f'{WORK}/t{k}'; n = build_frames(clip, simg, outdir)
        t0 = time.time(); ref, ref_slots = python_reference(outdir); tref = time.time() - t0
        mid = ref_slots[20:len(ref_slots) - 20]          # the clip itself (without the 20 padding frames each side)
        clip_ok = dyn_l[str(int(np.argmax(cls_dynamic(R.build_dynamic_feature_sequence([(r, l, p, 1.0 if np.any(r) else 0.0, 1.0 if np.any(l) else 0.0) for (r, l, p) in mid])))))] == w
        port = 8800 + k
        aplay_log = f'{WORK}/aplay{k}.log'
        if os.path.exists(aplay_log): os.remove(aplay_log)
        script = os.path.join(HERE, 'serve_fake_aplay.py') if PI_SPEAKER else os.path.join(OFF, 'pi_web_server.py')
        srv = subprocess.Popen([sys.executable, '-u', script, '--root', os.path.join(OFF, 'web_dist'), '--source-dir', outdir, '--fps', '30',
                                '--speed', str(SPEED), '--once', '--port', str(port), '--wait-client', '120'] + (['--speaker', 'plughw:CARD=test,DEV=0', '--volume', '1.0'] if PI_SPEAKER else []),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'FAKE_APLAY_LOG': aplay_log})
        lines = []
        threading.Thread(target=lambda: [lines.append(l.strip()) for l in srv.stdout], daemon=True).start()
        time.sleep(1.5)
        pg = br.new_page(); reqs = []; errs = []
        pg.on('request', lambda r: reqs.append(r.url)); pg.on('pageerror', lambda e: errs.append(str(e))); pg.set_default_timeout(120000)
        pg.goto(f'http://127.0.0.1:{port}/?trace=1&{QUERY}'); pg.click('#start')
        pg.wait_for_function('window.__app.ready === true || window.__app.error !== null', timeout=120000)
        last, stable, t_start = -1, 0, time.time()
        while time.time() - t_start < 400:
            time.sleep(1.0); a = pg.evaluate('({p: window.__app.processed, r: window.__app.received, e: window.__app.error})')
            if a['e']: break
            if a['p'] == last and a['r'] >= n - 2: stable += 1
            else: stable = 0
            last = a['p']
            if stable >= 4: break
        res = pg.evaluate('({events: window.__events, processed: window.__app.processed, received: window.__app.received, dropped: window.__app.dropped, gaps: window.__app.gaps, error: window.__app.error, trace: window.__trace, app: {delegate: window.__app.delegate, mode: window.__app.mode, msFrame: window.__app.msFrame, msHands: window.__app.msHands, msPose: window.__app.msPose}})')
        status = pg.evaluate("fetch('/status').then(r => r.json())")
        hint = pg.evaluate("!document.getElementById('audiohint').hidden")
        ui = pg.evaluate("({muted: document.getElementById('mute').checked, note: !document.getElementById('pispeaker').hidden})"); pg.close(); srv.terminate()
        external = sorted({u for u in reqs if not u.startswith((f'http://127.0.0.1:{port}', 'data:', 'blob:'))})
        br_events = [(e['kind'], e['idx'], e['n']) for e in res['events']]; py_events = [(e[0], e[1], e[3]) for e in ref]
        same_kind_idx = [(a, b) for a, b, _ in br_events] == [(a, b) for a, b, _ in py_events]
        same_exact = br_events == py_events
        audio = sorted({u.split('/audio/')[1] for u in reqs if '/audio/' in u})
        want_audio = sorted({f'{(i if kd == "static" else 45 + i):03d}.wav' for kd, i, _ in br_events})        # audio must follow what the BROWSER announced
        posts = [l for l in lines if l.startswith('word from phone')]
        wasm = sorted({u.split('/wasm/')[1] for u in reqs if '/wasm/' in u})
        print(f"[{k}] {w:8s} whole clip right: {clip_ok} | frames {n} | processed {res['processed']} received {res['received']} dropped {res['dropped']} | python events {py_events} | browser events {br_events}")
        print(f"     identical (kind, idx, frame): {same_exact} | identical (kind, idx): {same_kind_idx} | audio requested == expected: {audio == want_audio} {audio} | "
              f"POST /word received {len(posts)}/{len(br_events)} | page error: {res['error']} {errs[:1]} | python reference {tref:.0f}s")
        if k == 0: print('     wasm files requested:', wasm)
        if PI_SPEAKER:
            played = open(aplay_log).read().split() if os.path.exists(aplay_log) else []
            want_played = [f'{(i if kd == "static" else 45 + i):03d}.wav' for kd, i, _ in br_events]
            spk.append((played == want_played, ui['muted'] and ui['note'], not audio, status['speaker'] is True and status['words_spoken'] == len(want_played)))
            print(f"     Pi speaker: played {played} | expected (the announced words, in order) {want_played} | equal: {played == want_played} | phone muted itself: {ui['muted']}, note shown: {ui['note']} | "
                  f"audio requests from the phone: {audio} | /status speaker {status['speaker']} words_spoken {status['words_spoken']}")
        # ---- frame-by-frame: browser landmarks vs python landmarks on the same JPEG; and python router fed with the BROWSER's landmarks ----
        pres_mis, dif_h, dif_p, both_pose = 0, [], [], 0
        for tr in res['trace']:
            i = tr['seq'] - 1; pr, pl_, pp = ref_slots[i]
            for a_, b_ in ((np.array(tr['right']), pr), (np.array(tr['left']), pl_)):
                if bool(np.any(a_)) != bool(np.any(b_)): pres_mis += 1
                elif np.any(a_): dif_h.append(np.abs(a_ - b_).max())
            if np.any(tr['pose']) and np.any(pp): dif_p.append(np.abs(np.array(tr['pose']).reshape(6, 4)[:, :3] - pp.reshape(6, 4)[:, :3]).max())
        rec2 = make_router(); ev2 = []
        for tr in res['trace']:
            for e in rec2.process(tr['right'], tr['left'], tr['pose'], tr['t']): ev2.append((e[0], e[1], e[3]))
        ap_ = res['app']; print(f"     query '{QUERY}': mode {ap_['mode']} | MediaPipe on {ap_['delegate']} | per frame {ap_['msFrame']:.0f} ms (hands {ap_['msHands']:.0f}, pose {ap_['msPose']:.0f}) -> {1000 / max(ap_['msFrame'], 1e-6):.1f} fps possible")
        print(f"     requests to anything other than the Pi server (must be none: the page works offline): {external} | browser blocked audio: {hint}")
        print(f"     frames the Pi skipped for this client: {res['gaps']} | hand-slot presence differs in {pres_mis} slot-frames; hand landmark diff median {np.median(dif_h) if dif_h else float('nan'):.1e} max {np.max(dif_h) if dif_h else float('nan'):.1e}; "
              f"pose diff median {np.median(dif_p) if dif_p else float('nan'):.1e} max {np.max(dif_p) if dif_p else float('nan'):.1e}")
        print(f"     python router fed the browser's own landmarks announces {ev2} -> equals browser events: {ev2 == br_events}")
        truth_br = any(kd == 'dynamic' and dyn_l[str(i)] == w for kd, i, _ in br_events); truth_py = any(kd == 'dynamic' and dyn_l[str(i)] == w for kd, i, _ in py_events)
        summary.append((same_exact, same_kind_idx, res['dropped'] + res['gaps'], audio == want_audio, len(posts) == len(br_events), res['error'] is None and not external and not hint, truth_br, truth_py, ev2 == br_events, clip_ok))
    br.close()
print(f"SUMMARY over {len(summary)} clips: identical events {sum(s[0] for s in summary)}/{len(summary)}, identical words {sum(s[1] for s in summary)}/{len(summary)}, "
      f"lost/dropped frames {sum(s[2] for s in summary)}, audio matches browser events {sum(s[3] for s in summary)}/{len(summary)}, posts reached the Pi {sum(s[4] for s in summary)}/{len(summary)}, clean run (no page error, no request outside the Pi, audio not blocked) {sum(s[5] for s in summary)}/{len(summary)}, "
      f"JS router == python router on the browser's own landmarks {sum(s[8] for s in summary)}/{len(summary)} | truth word announced: browser {sum(s[6] for s in summary)}, python {sum(s[7] for s in summary)} (whole clip classified right, no router: {sum(s[9] for s in summary)}) | router {ROUTER}, padding {'own frame' if PAD_SELF else 'unrelated picture'}")
if PI_SPEAKER:
    print(f"PI SPEAKER SUMMARY over {len(spk)} clips: the Pi played exactly the announced clips, in order {sum(x[0] for x in spk)}/{len(spk)}, the phone muted itself and showed the note {sum(x[1] for x in spk)}/{len(spk)}, "
          f"the phone requested no audio {sum(x[2] for x in spk)}/{len(spk)}, /status counted the spoken words {sum(x[3] for x in spk)}/{len(spk)}")
