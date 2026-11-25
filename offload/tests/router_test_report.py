"""Held-out report for the tuned router2 configuration (router2.TUNED), on the test-split clips (signers not used for tuning) and on fresh negatives:
  1. the 45 clips of the earlier whole-clip baseline (tests/make_traces.py: manifests/dynamic/test.csv, Random(21), one clip per word)
  2. where the static announcements made during a dynamic clip fall (before / during / after the sign)
  3. ablation: one tuned ingredient switched off at a time (all 135 test clips + the fresh idle / approach streams)
python router_test_report.py <test.pkl> <idle2.pkl> [workers]"""
import sys, os, csv, random, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import router_lab as L, ref_recognizer as R, router2 as R2

G = {}


def init(test, idle):
    G['clips'] = L.load(test); seqs = L.load(idle)
    G['idle'] = [(L.idle_stream(s), s['word']) for s in seqs]
    G['appr'] = [(L.approach_stream(s, 0.6, 'below'), s['word']) for s in seqs] + [(L.approach_stream(s, 0.4, 'side'), s['word']) for s in seqs]


def factory(over):
    return lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, **{**R2.TUNED, **over})


def evaluate(item):
    name, over = item; f = factory(over)
    d = L.score(f, G['clips']); i = L.score_streams(f, G['idle']); a = L.score_streams(f, G['appr'])
    return name, d, i, a


ABLATIONS = [
    ('tuned (all ingredients)', {}),
    ('no hysteresis (v_off = v_on)', {'v_off': R2.TUNED['v_on']}),
    ('no pre-roll', {'pre_roll': 0.0}), ('no start delay (t_start 0)', {'t_start': 0.0}),
    ('stop dwell 0.2 s (not 0.45)', {'t_stop': 0.2}), ('min duration 0.35 s (not 0.6)', {'min_duration': 0.35}),
    ('hand presence >= 0.5 (not 0.15)', {'presence_min': 0.5}), ('straightness gate 1.6 on', {'straight_max': 1.6}),
    ('no static-pose gate', {'static_cons_max': 0.0}), ('no duplicate suppression', {'dup_window': 0.0}),
    ('confidence floor 0.4, no margin', {'dyn_floor': 0.4, 'margin_min': 0.0}), ('no margin (floor 0.7 only)', {'margin_min': 0.0}),
    ('drop frames without a hand', {'keep_empty_frames': False}), ('no resampling to 30 fps', {'resample': False}),
    ('no size normalisation (scale_ref 0)', {'scale_ref': 0.0}), ("motion source = notebook's reference point", {'source': 'orig'}), ('speed window 0.27 s (not 0.17)', {'speed_window': 0.27}),
]

if __name__ == '__main__':
    test, idle = sys.argv[1], sys.argv[2]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    init(test, idle); clips = G['clips']
    # ---- 1. the 45-clip baseline set ----
    rows = [r for r in csv.DictReader(open(L.ROOT + 'manifests/dynamic/test.csv', encoding='utf-8')) if r['valid'] == 'True']
    by = {}
    for r in rows: by.setdefault(r['word'], []).append(r)
    rng = random.Random(21); words = sorted(by); rng.shuffle(words)
    files = [rng.choice(by[w])['filepath'] for w in words[:45]]
    norm = lambda p: p.replace('\\', '/').split('/')[-1]
    pick = {norm(c['file']): c for c in clips}; sub = [pick[norm(f)] for f in files if norm(f) in pick]
    print(f'1) the 45-clip whole-clip baseline set: {len(sub)} of its 45 clips are in the test cache')
    ok = 0
    for c in sub:
        buf = [(c['right'][i], c['left'][i], c['pose'][i], 1.0 if np.any(c['right'][i]) else 0.0, 1.0 if np.any(c['left'][i]) else 0.0) for i in range(len(c['right']))]
        ok += L.DYN_L[str(int(np.argmax(L.cls_dynamic(R.build_dynamic_feature_sequence(buf)))))] == c['word']
    print(f'   whole clip classified in one go: {ok}/{len(sub)}')
    print(f"   notebook router : {L.fmt(L.score(lambda: R.Recognizer(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N), sub))}")
    print(f"   new router      : {L.fmt(L.score(factory({}), sub))}", flush=True)
    # ---- 2. where do the static announcements fall? ----
    where = {'before the sign': 0, 'during the sign': 0, 'after the sign': 0}; wrong_kind = 0
    for c in clips:
        ev, rec, (t0, t1) = L.run_clip(factory({}), c)
        for e in ev:
            if e[0] != 'static': continue
            where['before the sign' if e[3] < t0 else 'during the sign' if e[3] <= t1 else 'after the sign'] += 1
    print(f"\n2) static announcements while a dynamic clip plays (135 clips, new router): {where}", flush=True)
    # ---- 3. ablation ----
    print('\n3) ablation: tuned configuration with one ingredient changed (held-out clips; fresh idle / approach streams)')
    print(f"   {'':44s} | {'hit':>4s} {'clean':>5s} {'wrong':>5s} {'none':>4s} | {'idle':>4s} {'below+side':>10s} | static ok")
    with mp.Pool(workers, initializer=init, initargs=(test, idle)) as pool:
        for name, d, i, a in pool.imap(evaluate, ABLATIONS):
            print(f"   {name:44s} | {d['hit']:4d} {d['clean']:5d} {d['wrong_events']:5d} {d['none']:4d} | {i['seqs_with_false_dynamic']:2d}/90 {a['seqs_with_false_dynamic']:4d}/180   | {i['static_right']}/90", flush=True)
