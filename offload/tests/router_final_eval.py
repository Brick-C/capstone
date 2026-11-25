"""Final, held-out evaluation of a router2 configuration against the notebook router.
 - test clips (signers NOT used for tuning)    - fresh idle/approach streams (new noise seed AND different images)   - frame-rate sweep with timing jitter
python router_final_eval.py <params.json | tuned> <test.pkl> <idle2.pkl> [fps list, comma separated]     ('tuned' = router2.TUNED)"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import router_lab as L, ref_recognizer as R, router2 as R2

params = dict(R2.TUNED) if sys.argv[1] == 'tuned' else json.load(open(sys.argv[1])); params = params.get('params', params)
clips = L.load(sys.argv[2]); idle = L.load(sys.argv[3]); fps_list = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '30,20,15,12,10,8,6').split(',')]
orig = lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N)
new = lambda **o: (lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, **{**params, **o}))

# whole-clip upper bound (no router): all frames, masks from detection
ok = 0
for c in clips:
    buf = [(c['right'][i], c['left'][i], c['pose'][i], 1.0 if np.any(c['right'][i]) else 0.0, 1.0 if np.any(c['left'][i]) else 0.0) for i in range(len(c['right']))]
    ok += L.DYN_L[str(int(np.argmax(L.cls_dynamic(R.build_dynamic_feature_sequence(buf)))))] == c['word']
print(f'TEST split: {len(clips)} clips from signers not used for tuning. Whole clip classified in one go (the ceiling for any router): {ok}/{len(clips)} = {ok / len(clips):.1%}\n')
print('configuration:', params, '\n')

print('1) held-out clips at 30 fps')
for name, f in (('notebook router', orig), ('new router', new())):
    print(f'  {name:16s} {L.fmt(L.score(f, clips, fps=30.0))}', flush=True)

def neg(kind):
    out = []
    for s in idle:
        if kind == 'idle': out.append((L.idle_stream(s), s['word']))
        elif kind == 'below': out.append((L.approach_stream(s, 0.6, 'below'), s['word']))
        else: out.append((L.approach_stream(s, 0.4, 'side'), s['word']))
    return out
print('\n2) fresh negative streams (new noise seed, different images)')
for name, f in (('notebook router', orig), ('new router', new())):
    for kind in ('idle', 'below', 'side'):
        print(f'  {name:16s} {kind:5s} {L.fmt_neg(L.score_streams(f, neg(kind)))}', flush=True)

print('\n3) frame rate (each frame time = real time; 15% timing jitter; the model always gets what the router hands it)')
print(f"  {'fps':>4s} | {'notebook router':>50s} | {'new router (resampled to 30 fps)':>50s} | {'new router, no resampling':>50s}")
for fps in fps_list:
    tj = 0.15 / fps; cells = []
    for f in (orig, new(), new(resample=False)):
        m = L.score(f, clips, fps=fps, time_jitter=tj, seed=3)
        cells.append(f"hit {m['hit']:3d}/{m['n']} clean {m['clean']:3d} wrong ev {m['wrong_events']:3d} none {m['none']:3d}")
    print(f"  {fps:4g} | {cells[0]:>50s} | {cells[1]:>50s} | {cells[2]:>50s}", flush=True)

print('\n4) static signs and idle at each frame rate (new router): static word right in / false dynamic in 90 streams')
for fps in fps_list:
    i = L.score_streams(new(), [(L.idle_stream(s, fps=fps, time_jitter=0.15 / fps), s['word']) for s in idle])
    a = L.score_streams(new(), [(L.approach_stream(s, 0.6, 'below', fps=fps, time_jitter=0.15 / fps), s['word']) for s in idle])
    print(f"  {fps:4g} fps: idle: static right {i['static_right']}/{i['n']}, false dynamic {i['seqs_with_false_dynamic']} | approach from below: static right {a['static_right']}/{a['n']}, false dynamic {a['seqs_with_false_dynamic']}", flush=True)
