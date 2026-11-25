"""Step-by-step ablation of the router redesign on cached clips.   python router_exp.py <cache.pkl> [fps] [jitter]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import router_lab as L
import ref_recognizer as R
import router2 as R2

clips = L.load(sys.argv[1]); fps = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0; jit = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
kw = dict(fps=fps, jitter=jit)
orig = lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N)
def r2(**p): return lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, **p)

# router2 configured to behave like the notebook router, then one change at a time (cumulative)
NB = dict(source='orig', keep_empty_frames=False, resample=False, v_on=0.30, v_off=0.30, t_stop=0.20, pre_roll=0.0, min_duration=0.35, presence_min=0.5, straight_max=1.6)
steps = [
    ('notebook router (reference code)', orig),
    ('router2 set to notebook values', r2(**NB)),
    ('+ keep frames without a hand', r2(**{**NB, 'keep_empty_frames': True})),
    ('+ motion per source (hands, wrists as fallback)', r2(**{**NB, 'keep_empty_frames': True, 'source': 'hands_wrists'})),
    ('+ hysteresis (v_off 0.15) and stop dwell 0.4 s', r2(**{**NB, 'keep_empty_frames': True, 'source': 'hands_wrists', 'v_off': 0.15, 't_stop': 0.4})),
    ('+ pre-roll 0.3 s', r2(**{**NB, 'keep_empty_frames': True, 'source': 'hands_wrists', 'v_off': 0.15, 't_stop': 0.4, 'pre_roll': 0.3})),
    ('+ no approach gate, presence >= 0.25', r2(**{**NB, 'keep_empty_frames': True, 'source': 'hands_wrists', 'v_off': 0.15, 't_stop': 0.4, 'pre_roll': 0.3, 'straight_max': 0.0, 'presence_min': 0.25})),
]
print(f'{len(clips)} clips, {fps:g} fps, landmark jitter on padding {jit}')
for name, f in steps:
    print(f'{name:50s} {L.fmt(L.score(f, clips, **kw))}', flush=True)
