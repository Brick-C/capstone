"""Random search over router2 parameters. Tuning data: val (3 clips/word) + train (2 clips/word) + idle/approach streams. Test clips are NOT used here.
python router_search.py <val.pkl> <train.pkl> <idle.pkl> <n_configs> <seed> <out.jsonl> [workers]"""
import sys, os, json, random, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))

SPACE = dict(
    v_on=[0.15, 0.2, 0.3, 0.4, 0.5], v_off=[0.06, 0.1, 0.15, 0.2, 0.3], t_stop=[0.2, 0.3, 0.45, 0.6, 0.8], t_start=[0.0, 0.07, 0.15], pre_roll=[0.0, 0.2, 0.4],
    min_duration=[0.3, 0.45, 0.6, 0.9], presence_min=[0.15, 0.25, 0.35, 0.5], straight_max=[0.0, 1.2, 1.4], min_path=[0.0, 0.08, 0.15, 0.25],
    dyn_floor=[0.4, 0.55, 0.7, 0.85], margin_min=[0.0, 0.15, 0.3], speed_window=[0.17, 0.27, 0.4], source=['hands_wrists', 'hands', 'orig'],
    static_cons_max=[0.0, 0.6, 0.7, 0.8], dup_window=[0.0, 1.5, 3.0])
_G = {}


def _init(val, train, idle):
    import router_lab as L
    _G['L'] = L; _G['clips'] = L.load(val) + L.load(train); idle_seqs = L.load(idle)
    _G['idle'] = [(L.idle_stream(s), s['word']) for s in idle_seqs]
    _G['appr'] = [(L.approach_stream(s, 0.6, 'below'), s['word']) for s in idle_seqs] + [(L.approach_stream(s, 0.4, 'side'), s['word']) for s in idle_seqs]


def evaluate(params):
    L = _G['L']; import router2 as R2
    fac = lambda: R2.Router2(L.cls_static, L.cls_dynamic, L.STA_N, L.DYN_N, **params)
    d = L.score(fac, _G['clips']); i = L.score_streams(fac, _G['idle']); a = L.score_streams(fac, _G['appr'])
    n = d['n']
    dyn = (d['clean'] + 0.5 * (d['hit'] - d['clean'])) / n - 0.1 * d['wrong_events'] / n
    neg = 3.0 * (i['seqs_with_false_dynamic'] + a['seqs_with_false_dynamic']) / (i['n'] + a['n'])
    stat = 1.0 * (1 - i['static_right'] / i['n'])
    return {'params': params, 'J': dyn - neg - stat, 'dyn': {k: d[k] for k in ('n', 'hit', 'clean', 'none', 'dyn_events', 'wrong_events', 'precision', 'median_latency_s')},
            'idle': i, 'approach': a}


def sample(rng):
    while True:
        p = {k: rng.choice(v) for k, v in SPACE.items()}
        if p['v_off'] <= p['v_on']:
            return p


if __name__ == '__main__':
    val, train, idle, n, seed, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 5
    rng = random.Random(seed); cfgs = [sample(rng) for _ in range(n)]
    with mp.Pool(workers, initializer=_init, initargs=(val, train, idle)) as pool, open(out, 'w') as fo:
        for k, r in enumerate(pool.imap_unordered(evaluate, cfgs)):
            fo.write(json.dumps(r) + '\n'); fo.flush()
            if (k + 1) % 10 == 0: print(k + 1, '/', n, flush=True)
    print('done')
