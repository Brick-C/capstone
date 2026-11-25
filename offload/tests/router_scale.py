"""How much does the router depend on how big the signer looks in the picture (camera lens, distance)? Landmark x,y are scaled about the picture centre
by s (s < 1: farther away / wider lens). The classifier features are scale-invariant (wrist-relative hands, shoulder-normalised pose), so only the router can change.

  python router_scale.py sweep  <val.pkl> <train.pkl>   choose scale_ref on the TUNING clips (the test clips are not touched)
  python router_scale.py test   <test.pkl>              notebook router vs router2 without / with the size normalisation, on the held-out clips
  python router_scale.py idle   <idle2.pkl>             false triggers when both shoulders are visible and speeds are multiplied by up to 3 (worst case: landmark jitter
                                                        does not shrink with the picture)"""
import sys, os, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import router_lab as L, ref_recognizer as R, router2 as R2

G = {}


def scale_clip(c, s):
    def f(a, dims):                                   # hand: 21 x [x,y,z]; pose24: 6 x [x,y,z,visibility]
        a = a.copy().reshape(len(a), -1, dims); nz = np.any(a != 0, axis=2)
        a[:, :, 0] = np.where(nz, 0.5 + s * (a[:, :, 0] - 0.5), 0); a[:, :, 1] = np.where(nz, 0.5 + s * (a[:, :, 1] - 0.5), 0)
        a[:, :, 2] = np.where(nz, s * a[:, :, 2], 0)            # depth is in the same units as x: it must shrink too, or the 3-D normalisations of the features change
        return a.reshape(len(a), -1).astype(np.float32)
    return {**c, 'right': f(c['right'], 3), 'left': f(c['left'], 3), 'pose': f(c['pose'], 4)}


def factory(kind, ref=None):
    if kind == 'old': return lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N)
    return lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, **{**R2.TUNED, 'scale_ref': ref if ref is not None else (0.0 if kind == 'new0' else R2.TUNED['scale_ref'])})


def init(paths):
    G['clips'] = [c for p in paths for c in L.load(p)]


def job_clips(a):
    kind, ref, s = a
    m = L.score(factory(kind, ref), [scale_clip(c, s) for c in G['clips']])
    return kind, ref, s, m['hit'], m['clean'], m['wrong_events'], m['none'], m['n']


def with_shoulders(stream, sw):
    pose = np.zeros(24, np.float32); pose[0:2] = (0.5 - sw / 2, 0.75); pose[3] = 0.9; pose[4:6] = (0.5 + sw / 2, 0.75); pose[7] = 0.9
    return [(r, l, pose, t) for (r, l, _, t) in stream]


def job_idle(a):
    ref, sw, fps = a; seqs = G['clips']; f = factory('new', ref); tj = 0.15 / fps
    st = {'idle': [(with_shoulders(L.idle_stream(q, fps=fps, time_jitter=tj), sw), q['word']) for q in seqs],
          'below': [(with_shoulders(L.approach_stream(q, 0.6, 'below', fps=fps, time_jitter=tj), sw), q['word']) for q in seqs],
          'side': [(with_shoulders(L.approach_stream(q, 0.4, 'side', fps=fps, time_jitter=tj), sw), q['word']) for q in seqs]}
    r = {k: L.score_streams(f, v) for k, v in st.items()}
    return ref, sw, fps, r['idle']['seqs_with_false_dynamic'], r['below']['seqs_with_false_dynamic'], r['side']['seqs_with_false_dynamic'], r['idle']['static_right'], len(seqs)


if __name__ == '__main__':
    mode = sys.argv[1]; paths = sys.argv[2:]
    if mode == 'sweep': jobs, fn = [('new', ref, s) for ref in (0.0, 0.22, 0.26, 0.30, 0.34) for s in (1.0, 0.7, 0.5)], job_clips
    elif mode == 'test': jobs, fn = [(k, None, s) for s in (1.4, 1.0, 0.8, 0.6, 0.5, 0.4) for k in ('old', 'new0', 'new')], job_clips
    else: jobs, fn = [(ref, sw, fps) for ref in (0.0, 0.30) for sw in (0.60, 0.30, 0.15, 0.10) for fps in (30.0, 8.0)], job_idle
    with mp.Pool(12, initializer=init, initargs=(paths,)) as pool:
        for r in pool.imap(fn, jobs):
            if fn is job_clips: print(f'{r[0]:4s} scale_ref {r[1] if r[1] is not None else "-"} | picture scale {r[2]:.1f}: hit {r[3]}/{r[7]} clean {r[4]} wrong {r[5]} none {r[6]}', flush=True)
            else: print(f'scale_ref {r[0]:.2f} | shoulders {r[1]:.2f} | {r[2]:g} fps: false dynamic idle {r[3]}/{r[7]}, below {r[4]}/{r[7]}, side {r[5]}/{r[7]} | static right {r[6]}/{r[7]}', flush=True)
