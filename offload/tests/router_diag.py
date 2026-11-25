"""Why does the notebook's router fail on clean dataset clips at 30 fps?  python router_diag.py <cache.pkl>"""
import sys, os, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_lab as L
import ref_recognizer as R

clips = L.load(sys.argv[1])
fac = lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N)

# ---- 1. outcome of every buffer the router closed, and how many buffers a single sign got ----
outcomes = collections.Counter(); per_clip = []; overlap_out = collections.Counter(); switch = tot_moving = 0
for c in clips:
    ev, rec, (t0, t1) = L.run_clip(fac, c)
    ov = [e for e in rec.log if e['t_start'] is not None and e['t_start'] < t1 and e['t_end'] > t0]
    per_clip.append(len(ov))
    for e in rec.log: outcomes[e['outcome']] += 1
    for e in ov:
        o = e['outcome']
        if o == 'announced': o = 'announced_correct' if L.DYN_L[str(e['idx'])] == c['word'] else 'announced_WRONG'
        overlap_out[o] += 1
    # how often does the reference point switch source (hand centroid <-> wrist midpoint) in frames the router calls "moving"?
    stream, _, _ = L.make_stream(c); hist = []; prev_src = None
    import collections as C
    h = C.deque(maxlen=R.MOTION_WINDOW)
    for r, l, p, t in stream:
        src = 'hand' if (np.any(r) or np.any(l)) else 'pose'
        h.append(R.motion_reference_point(r, l, p)); moving = R.motion_score(h) > R.MOTION_THRESHOLD
        if moving:
            tot_moving += 1; switch += (prev_src is not None and src != prev_src)
        prev_src = src
n = len(clips); pc = np.array(per_clip)
print(f'{n} clips at 30 fps, notebook router')
print('buffers that overlap the sign, per clip: 0 ->', int((pc == 0).sum()), '| 1 ->', int((pc == 1).sum()), '| 2 ->', int((pc == 2).sum()), '| 3 or more ->', int((pc >= 3).sum()), f'(mean {pc.mean():.2f})')
print('what happened to those buffers:', dict(overlap_out))
print('all buffers closed during the streams (including padding):', dict(outcomes))
print(f'frames flagged moving: {tot_moving}; of those, the reference point switched between hand and pose source: {switch} ({switch / max(tot_moving, 1):.1%})')

# ---- 2. is the model hurt by the notebook dropping frames with no hand? (whole clip, no router) ----
ok_all = ok_drop = 0; pres = []
for c in clips:
    buf = [(c['right'][i], c['left'][i], c['pose'][i], 1.0 if np.any(c['right'][i]) else 0.0, 1.0 if np.any(c['left'][i]) else 0.0) for i in range(len(c['right']))]
    full = R.build_dynamic_feature_sequence(buf); drop = R.build_dynamic_feature_sequence([f for f in buf if f[3] or f[4]] or buf)
    ok_all += L.DYN_L[str(int(np.argmax(L.cls_dynamic(full))))] == c['word']; ok_drop += L.DYN_L[str(int(np.argmax(L.cls_dynamic(drop))))] == c['word']
    pres.append(np.mean([f[3] or f[4] for f in buf]))
print(f'\nwhole clip classified in one go (no router): all frames kept {ok_all}/{n} = {ok_all / n:.1%} | frames without a hand dropped (the notebook live buffer) {ok_drop}/{n} = {ok_drop / n:.1%} | mean hand presence {np.mean(pres):.0%}')
