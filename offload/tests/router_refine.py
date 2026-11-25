"""Greedy coordinate refinement of the best random-search configs (same tuning data and objective; test clips are NOT used).
python router_refine.py <val.pkl> <train.pkl> <idle.pkl> <search.jsonl> <out.json> [top_k] [rounds] [workers]"""
import sys, os, json, random, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_search as S

if __name__ == '__main__':
    val, train, idle, src, out = sys.argv[1:6]
    top_k = int(sys.argv[6]) if len(sys.argv) > 6 else 3; rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 2; workers = int(sys.argv[8]) if len(sys.argv) > 8 else 12
    rows = sorted((json.loads(l) for l in open(src)), key=lambda r: -r['J'])[:top_k]
    results = []
    with mp.Pool(workers, initializer=S._init, initargs=(val, train, idle)) as pool:
        for r0 in rows:
            best = r0; rng = random.Random(7)
            for rnd in range(rounds):
                keys = list(S.SPACE); rng.shuffle(keys)
                for k in keys:
                    cands = [{**best['params'], k: v} for v in S.SPACE[k] if v != best['params'][k]]
                    cands = [c for c in cands if c['v_off'] <= c['v_on']]
                    if not cands: continue
                    res = pool.map(S.evaluate, cands)
                    top = max(res, key=lambda r: r['J'])
                    if top['J'] > best['J'] + 1e-9:
                        best = top; print(f"  {k} -> {best['params'][k]}: J {best['J']:.3f}", flush=True)
            results.append(best); print('start J', round(r0['J'], 3), '-> refined J', round(best['J'], 3), flush=True)
    json.dump(sorted(results, key=lambda r: -r['J']), open(out, 'w'), indent=1)
    print('done')
