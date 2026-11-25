"""Landmark streams + the Python router2's answers, for the JavaScript port to be compared against (tests/parity_router2.mjs).
Streams come from the cached dataset clips and negative sequences (router_lab), at several frame rates with timing jitter, plus synthetic cases that
reach every branch of the router: a sign repeated within the duplicate window, wrist-only motion (no hand detected), random hand drop-outs.
Every classifier call is recorded (input + probabilities from the real tflite models), so the JavaScript run can be fed the same probabilities and
its features and decisions compared.
python make_traces2.py <test.pkl> <idle2.pkl> <out.json> [max_streams]"""
import sys, os, json, base64
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import router_lab as L, router2 as R2

b64 = lambda a, dt: base64.b64encode(np.ascontiguousarray(a, dt).tobytes()).decode()
clips, idle = L.load(sys.argv[1]), L.load(sys.argv[2]); out_path = sys.argv[3]; MAXS = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
rng = np.random.default_rng(5)
calls = {'static': [], 'dynamic': []}


def cls_static(x):
    p = L.cls_static(x); calls['static'].append({'feat': b64(np.asarray(x).ravel(), np.float32), 'probs': b64(p, np.float64)}); return p


def cls_dynamic(x):
    p = L.cls_dynamic(x); a = np.asarray(x, np.float32).reshape(122, 152); used = int(np.flatnonzero(np.any(a != 0, axis=1)).max() + 1) if np.any(a != 0) else 0
    calls['dynamic'].append({'rows': used, 'seq': b64(a[:used], np.float32), 'probs': b64(p, np.float64)}); return p


streams = []          # (name, params, [(right, left, pose, t)])
def add(name, stream, params=None): streams.append((name, R2.TUNED if params is None else params, stream))


# 1. dataset clips: 30 fps clean, 15 / 8 / 6 fps with timing jitter
pick = list(range(0, len(clips), 4))
for k, i in enumerate(pick):
    c = clips[i]; fps = [30.0, 30.0, 15.0, 10.0, 8.0, 6.0][k % 6]
    s, _, _ = L.make_stream(c, fps=fps, time_jitter=0.15 / fps if fps < 30 else 0.0, seed=k)
    add(f'clip{i}@{fps:g}', s)
# 2. negatives: idle and approach, various rates
for k in range(0, len(idle), 6):
    fps = [30.0, 12.0, 6.0][(k // 6) % 3]; tj = 0.15 / fps
    add(f'idle{k}@{fps:g}', L.idle_stream(idle[k], fps=fps, time_jitter=tj, seed=k))
    add(f'below{k}@{fps:g}', L.approach_stream(idle[k], 0.6, 'below', fps=fps, time_jitter=tj, seed=k))
    add(f'side{k}@{fps:g}', L.approach_stream(idle[k], 0.4, 'side', fps=fps, time_jitter=tj, seed=k))
# 3. the same sign twice within the duplicate window (and once after a long pause)
for k, i in enumerate((3, 40, 77)):
    c = clips[i]; s1, _, _ = L.make_stream(c, fps=30.0, pre=0.3, post=0.4)
    s2 = [(r, l, p, t + s1[-1][3] + 1 / 30.0) for (r, l, p, t) in L.make_stream(c, fps=30.0, pre=0.3 if k < 2 else 4.5, post=1.0)[0]]
    add(f'twice{i}', s1 + s2)
# 4. wrist-only motion: no hand detected, pose wrists (visibility 0.9) swinging
for k in range(2):
    s = []
    for n in range(90):
        t = n / 30.0; pose = np.zeros(24, np.float32); pose[3] = pose[7] = 0.9
        sw = 0.30 - 0.12 * k; pose[0:3] = (0.5 - sw / 2, 0.5, 0.0); pose[4:7] = (0.5 + sw / 2, 0.5, 0.0)       # the second stream has narrow shoulders: size normalisation x1.7
        wx = 0.5 + 0.25 * np.sin(2 * np.pi * (1.2 + 0.5 * k) * t) * (1 if 15 <= n < 60 else 0.02)
        pose[16:18] = (wx - 0.1, 0.55); pose[19] = 0.9; pose[20:22] = (wx + 0.1, 0.55); pose[23] = 0.9
        s.append((np.zeros(63, np.float32), np.zeros(63, np.float32), pose, t))
    add(f'wrist{k}', s)
# 5. random hand drop-outs inside real signs, both hands swapped, at 30 fps
for k in range(8):
    c = clips[(11 * k + 5) % len(clips)]; s, _, _ = L.make_stream(c, fps=30.0)
    drop = rng.random(len(s)) < 0.2; swap = k % 2 == 1
    s = [(np.zeros(63, np.float32) if d else (l if swap else r), np.zeros(63, np.float32) if d else (r if swap else l), p, t) for (r, l, p, t), d in zip(s, drop)]
    add(f'dropout{k}', s)
# 6. other parameter sets on a few streams (the defaults and each switch)
variants = [('defaults', {}), ('no_resample', {**R2.TUNED, 'resample': False}), ('drop_empty', {**R2.TUNED, 'keep_empty_frames': False}),
            ('src_orig', {**R2.TUNED, 'source': 'orig'}), ('src_hands', {**R2.TUNED, 'source': 'hands'}), ('src_wrists', {**R2.TUNED, 'source': 'wrists'}),
            ('straight_path', {**R2.TUNED, 'straight_max': 1.6, 'min_path': 0.1, 'static_cons_max': 0.0, 'dup_window': 0.0}), ('min_path_big', {**R2.TUNED, 'min_path': 1.5})]
for vi, (vn, vp) in enumerate(variants):
    for k in range(3):
        c = clips[(17 * k + 9 * vi) % len(clips)]; fps = (30.0, 15.0, 8.0)[k]
        add(f'{vn}/clip@{fps:g}', L.make_stream(c, fps=fps, time_jitter=0.15 / fps if fps < 30 else 0.0, seed=vi)[0], vp)
    add(f'{vn}/wrist', streams[[n for n, _, _ in streams].index('wrist0')][2], vp)
    add(f'{vn}/below', L.approach_stream(idle[vi * 7 % len(idle)], 0.6, 'below'), vp)

traces = []
for name, params, stream in streams[:MAXS]:
    calls['static'].clear(); calls['dynamic'].clear()
    r = R2.Router2(cls_static, cls_dynamic, L.STA_N, L.DYN_N, **params); events = []
    for rr, ll, pp, t in stream:
        for e in r.process(rr, ll, pp, t): events.append([e[0], int(e[1]), float(e[2]), int(e[3])])
    traces.append({'name': name, 'params': params, 'n': len(stream), 't': [float(s[3]) for s in stream],
                   'right': b64(np.array([s[0] for s in stream]), np.float32), 'left': b64(np.array([s[1] for s in stream]), np.float32), 'pose': b64(np.array([s[2] for s in stream]), np.float32),
                   'events': events, 'outcomes': [e['outcome'] for e in r.log],
                   'calls': {'static': list(calls['static']), 'dynamic': list(calls['dynamic'])},
                   'names_static': {str(k): v for k, v in L.STA_N.items()}, 'names_dynamic': {str(k): v for k, v in L.DYN_N.items()}})
oc = {}
for tr in traces:
    for o in tr['outcomes']: oc[o] = oc.get(o, 0) + 1
print(f"{len(traces)} streams | events {sum(len(t['events']) for t in traces)} ({sum(e[0] == 'dynamic' for t in traces for e in t['events'])} dynamic) | "
      f"static classifier calls {sum(len(t['calls']['static']) for t in traces)} | dynamic calls {sum(len(t['calls']['dynamic']) for t in traces)} | buffer outcomes {oc}")
json.dump(traces, open(out_path, 'w')); print('saved', out_path, f'{os.path.getsize(out_path) / 1e6:.1f} MB')
