"""Which per-buffer signal separates REAL dynamic signs (cached clips) from a hand moving into a static pose (synthetic approach streams)?
Computed for each candidate buffer: straightness, path length, peak speed, duration, handshape variation, and static-classifier consistency
(share of hand frames whose static top-1 is the modal class x its mean confidence).   python gate_features.py <val.pkl> <idle.pkl>"""
import sys, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import router_lab as L, ref_recognizer as R


def feats(frames):
    """frames: [(right, left, pose)] at 30 fps (one candidate buffer)"""
    hands = [(r, l) for r, l, p in frames if np.any(r) or np.any(l)]
    if len(hands) < 3: return None
    pts = np.array([np.mean([h.reshape(21, 3)[:, :2].mean(axis=0) for h in (r, l) if np.any(h)], axis=0) for r, l in hands])
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1) * 30.0
    path = float(d.sum() / 30.0); end = float(np.linalg.norm(pts[-1] - pts[0]))
    shapes = np.array([R.normalize_hand(r if np.any(r) else l) for r, l in hands]); shape_var = float(np.mean(np.std(shapes, axis=0)))
    top = []; conf = []
    for r, l in hands:
        pr = L.cls_static(R.build_static_feature(r, l)); top.append(int(np.argmax(pr))); conf.append(float(pr.max()))
    cnt = collections.Counter(top); modal, n = cnt.most_common(1)[0]
    cons = n / len(top) * float(np.mean([c for t, c in zip(top, conf) if t == modal]))
    return {'straight': 999.0 if end < 1e-6 else path / end, 'path': path, 'peak_speed': float(d.max()), 'dur': len(frames) / 30.0, 'shape_var': shape_var, 'static_cons': cons, 'presence': len(hands) / len(frames)}


def auc(pos, neg):
    """probability that a random positive has a larger value than a random negative"""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


clips = L.load(sys.argv[1]); idle = L.load(sys.argv[2])
sign = [f for f in (feats(list(zip(c['right'], c['left'], c['pose']))) for c in clips) if f]
appr = []
for s in idle:
    for secs, direction in ((0.6, 'below'), (0.4, 'side'), (1.0, 'below')):
        st = L.approach_stream(s, secs, direction); n0 = int(round(0.5 * 30))      # the moving part: from the first frame with a hand to the end of the approach
        fr = [(r, l, p) for r, l, p, t in st][n0 - 2: n0 + int(secs * 30) + 6]
        f = feats(fr)
        if f: appr.append(f)
print(f'{len(sign)} real sign clips vs {len(appr)} approach buffers (hand moving into a static pose)\n')
print(f"{'signal':12s} {'real signs: median [p10-p90]':34s} {'approach: median [p10-p90]':34s} AUC(sign>approach)")
for k in ('straight', 'path', 'peak_speed', 'dur', 'shape_var', 'static_cons', 'presence'):
    a = np.array([f[k] for f in sign]); b = np.array([f[k] for f in appr])
    print(f"{k:12s} {np.median(a):8.3f} [{np.percentile(a, 10):7.3f} - {np.percentile(a, 90):7.3f}]        {np.median(b):8.3f} [{np.percentile(b, 10):7.3f} - {np.percentile(b, 90):7.3f}]        {auc(a, b):.2f}")
print('\nshare of real signs / approach buffers that a gate "reject if static_cons >= x" would remove:')
for x in (0.5, 0.6, 0.7, 0.8, 0.9):
    print(f"  x={x}: real signs rejected {np.mean([f['static_cons'] >= x for f in sign]):.0%} | approach buffers rejected {np.mean([f['static_cons'] >= x for f in appr]):.0%}")
print('share removed by "reject if straightness < s":')
for sv in (1.2, 1.4, 1.6, 2.0):
    print(f"  s={sv}: real signs rejected {np.mean([f['straight'] < sv for f in sign]):.0%} | approach buffers rejected {np.mean([f['straight'] < sv for f in appr]):.0%}")
