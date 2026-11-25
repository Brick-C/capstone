import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np, router_lab as L, ref_recognizer as R, router2 as R2
idle = L.load(sys.argv[1])
def streams(kind):
    out = []
    for s in idle:
        if kind == 'idle': out.append((L.idle_stream(s), s['word']))
        elif kind == 'below': out.append((L.approach_stream(s, 0.6, 'below'), s['word']))
        elif kind == 'side': out.append((L.approach_stream(s, 0.4, 'side'), s['word']))
    return out
# how jittery is the detected idle hand? (router motion score statistics)
import collections
sc = []
for s in idle:
    h = collections.deque(maxlen=8); a = []
    for r_, l_, p_, t in L.idle_stream(s):
        h.append(R.motion_reference_point(r_, l_, p_)); a.append(R.motion_score(h))
    sc += a
pres = np.mean([np.mean([np.any(a) or np.any(b) for a, b in zip(s['right'], s['left'])]) for s in idle])
print(f"idle sequences: {len(idle)} (noise + sway variants); hand detected in {pres:.1%} of frames; notebook motion score (per frame at 30 fps): median {np.median(sc):.4f} p95 {np.percentile(sc, 95):.4f} p99 {np.percentile(sc, 99):.4f} max {np.max(sc):.4f} | threshold 0.010")
orig = lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N)
NB = dict(source='orig', keep_empty_frames=False, resample=False)
variants = {'notebook router': orig,
            'router2 + hysteresis/dwell/keep frames, approach gate OFF': lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, v_off=0.15, t_stop=0.4, presence_min=0.25, straight_max=0.0),
            'same, approach gate ON (1.6)': lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, v_off=0.15, t_stop=0.4, presence_min=0.25, straight_max=1.6)}
for name, f in variants.items():
    for kind in ('idle', 'below', 'side'):
        print(f'{name:58s} {kind:5s} {L.fmt_neg(L.score_streams(f, streams(kind)))}', flush=True)
