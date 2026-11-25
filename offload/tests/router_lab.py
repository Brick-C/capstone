"""Offline lab for the motion router: replay cached dataset clips as a live stream (any frame rate, optional landmark jitter on the still padding),
run a router class on it, and score the announcements.

A router class must provide  process(right, left, pose, t) -> list of ('static'|'dynamic', idx, conf, frame_number)  and a  .log  list.
Scoring is per clip (one dynamic sign per clip): a clip is a HIT if its true word was announced, CLEAN if the only dynamic announcement is
that word; wrong announcements and static announcements are counted separately.
"""
import json, os, pickle, sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
ROOT = 'C:/Projects/copy-capstone/'
DYN_L = json.load(open(ROOT + 'metadata/dynamic_index_to_label.json', encoding='utf-8')); STA_L = json.load(open(ROOT + 'metadata/static_index_to_label.json', encoding='utf-8'))
DYN_N = {int(k): v for k, v in json.load(open(ROOT + 'metadata/dynamic_index_to_bangla.json', encoding='utf-8')).items()}
STA_N = {int(k): v for k, v in json.load(open(ROOT + 'metadata/static_index_to_bangla.json', encoding='utf-8')).items()}
_ms = Interpreter(model_path=ROOT + 'models/tflite/static_mlp_dynamic_range.tflite'); _ms.allocate_tensors(); _si, _so = _ms.get_input_details()[0], _ms.get_output_details()[0]
_md = Interpreter(model_path=ROOT + 'models/tflite/dynamic_transformer_distilled_dynamic_range.tflite'); _md.allocate_tensors(); _di, _do = _md.get_input_details()[0], _md.get_output_details()[0]


def cls_static(x):
    _ms.set_tensor(_si['index'], np.asarray(x, np.float32).reshape(1, 63)); _ms.invoke(); return _ms.get_tensor(_so['index'])[0].astype(np.float64)


def cls_dynamic(x):
    _md.set_tensor(_di['index'], np.asarray(x, np.float32).reshape(1, 122, 152)); _md.invoke(); return _md.get_tensor(_do['index'])[0].astype(np.float64)


def load(path):
    return pickle.load(open(path, 'rb'))


def make_stream(clip, fps=30.0, pre=0.5, post=1.0, jitter=0.0, seed=0, time_jitter=0.0):
    """-> list of (right, left, pose, t). The clip is padded with its own first/last frame held for `pre`/`post` seconds (landmark noise `jitter`
    added to the padding only), then sampled at `fps` (nearest source frame, optionally with random timing jitter, as a busy phone would give)."""
    rng = np.random.default_rng(seed); src_fps = clip['fps']
    npre, npost = int(round(pre * src_fps)), int(round(post * src_fps))
    R, L, P = clip['right'], clip['left'], clip['pose']
    def noisy(a):
        return a if jitter == 0 else np.where(a != 0, a + rng.normal(0, jitter, a.shape), 0)
    frames = [(noisy(R[0]), noisy(L[0]), P[0]) for _ in range(npre)] + [(R[i], L[i], P[i]) for i in range(len(R))] + [(noisy(R[-1]), noisy(L[-1]), P[-1]) for _ in range(npost)]
    n = len(frames); out = []; t = 0.0; step = 1.0 / fps
    while True:
        tt = t + (rng.normal(0, time_jitter) if time_jitter else 0.0)
        i = int(round(max(0.0, tt) * src_fps))
        if i >= n: break
        out.append((frames[i][0], frames[i][1], frames[i][2], i / src_fps)); t += step
    return out, npre, npre + len(R)


def run_clip(router_factory, clip, **kw):
    stream, s0, s1 = make_stream(clip, **kw)
    rec = router_factory(); ev = []
    for r, l, p, t in stream:
        for e in rec.process(r, l, p, t): ev.append((e[0], e[1], e[2], t))
    return ev, rec, (s0 / clip['fps'], s1 / clip['fps'])


def score(router_factory, clips, **kw):
    hit = clean = none = 0; dyn_ev = wrong = stat = 0; lat = []; per = []
    for c in clips:
        ev, rec, (t0, t1) = run_clip(router_factory, c, **kw)
        dyn = [e for e in ev if e[0] == 'dynamic']; ok = [e for e in dyn if DYN_L[str(e[1])] == c['word']]
        hit += bool(ok); clean += (len(dyn) == 1 and len(ok) == 1); none += (len(dyn) == 0)
        dyn_ev += len(dyn); wrong += len(dyn) - len(ok); stat += sum(1 for e in ev if e[0] == 'static')
        if ok: lat.append(ok[0][3] - t1)
        per.append((c['word'], len(dyn), bool(ok)))
    n = len(clips)
    return {'n': n, 'hit': hit, 'clean': clean, 'none': none, 'dyn_events': dyn_ev, 'wrong_events': wrong, 'static_events': stat,
            'precision': (dyn_ev - wrong) / dyn_ev if dyn_ev else float('nan'), 'median_latency_s': float(np.median(lat)) if lat else float('nan'), 'per_clip': per}


def fmt(m):
    return (f"hit {m['hit']}/{m['n']} ({m['hit'] / m['n']:.0%}) | clean {m['clean']}/{m['n']} | no announcement {m['none']} | dynamic announcements {m['dyn_events']} "
            f"(wrong {m['wrong_events']}, precision {m['precision']:.0%}) | static announcements {m['static_events']} | median delay after the sign ends {m['median_latency_s']:.2f}s")


# ---------------- negative tests: idle hand and hand rising into a static pose ----------------
def _sample(frames, src_fps, fps, time_jitter=0.0, seed=0):
    rng = np.random.default_rng(seed); out = []; t = 0.0; n = len(frames)
    while True:
        tt = t + (rng.normal(0, time_jitter) if time_jitter else 0.0)
        i = int(round(max(0.0, tt) * src_fps))
        if i >= n: break
        out.append((frames[i][0], frames[i][1], frames[i][2], i / src_fps)); t += 1.0 / fps
    return out


def _shift(h, ox, oy):
    if not np.any(h): return h
    a = h.reshape(21, 3).copy(); a[:, 0] += ox; a[:, 1] += oy
    return a.flatten()


def _visible(h):
    if not np.any(h): return False
    c = h.reshape(21, 3)[:, :2].mean(axis=0)
    return 0.02 < c[0] < 0.98 and 0.02 < c[1] < 0.98


def idle_stream(seq, fps=30.0, **kw):
    frames = [(seq['right'][i], seq['left'][i], seq['pose'][i]) for i in range(len(seq['right']))]
    return _sample(frames, seq['fps'], fps, **kw)


def approach_stream(seq, secs=0.6, direction='below', rest=0.5, fps=30.0, **kw):
    """no hand for `rest` s, then the detected hand slides in from below/the side over `secs` seconds (smoothstep) and is held (the idle sequence)."""
    sfps = seq['fps']; start = {'below': (0.0, 0.7), 'side': (0.7, 0.2)}[direction]
    z63, z24 = np.zeros(63), np.zeros(24)
    frames = [(z63, z63, z24)] * int(round(rest * sfps)); n_app = max(2, int(round(secs * sfps)))
    r0, l0 = seq['right'][0], seq['left'][0]
    for k in range(n_app):
        u = (k + 1) / n_app; s = 3 * u * u - 2 * u ** 3; ox, oy = start[0] * (1 - s), start[1] * (1 - s)
        r, l = _shift(r0, ox, oy), _shift(l0, ox, oy)
        frames.append((r if _visible(r) else z63, l if _visible(l) else z63, z24))
    frames += [(seq['right'][i], seq['left'][i], seq['pose'][i]) for i in range(len(seq['right']))]
    return _sample(frames, sfps, fps, **kw)


def score_streams(router_factory, streams_with_word):
    """streams_with_word: [(stream, static_word)] ->  false dynamic announcements, static announcements right/wrong"""
    false_dyn = seq_dyn = right = wrong = 0
    for stream, word in streams_with_word:
        rec = router_factory(); ev = []
        for r, l, p, t in stream:
            for e in rec.process(r, l, p, t): ev.append(e)
        d = sum(1 for e in ev if e[0] == 'dynamic'); false_dyn += d; seq_dyn += d > 0
        st = [e for e in ev if e[0] == 'static']
        right += any(STA_L[str(e[1])] == word for e in st); wrong += sum(STA_L[str(e[1])] != word for e in st)
    n = len(streams_with_word)
    return {'n': n, 'false_dynamic_events': false_dyn, 'seqs_with_false_dynamic': seq_dyn, 'static_right': right, 'static_wrong_events': wrong}


def fmt_neg(m):
    return (f"{m['seqs_with_false_dynamic']}/{m['n']} sequences got a false dynamic announcement ({m['false_dynamic_events']} events) | "
            f"correct static word announced in {m['static_right']}/{m['n']} | wrong static announcements {m['static_wrong_events']}")
