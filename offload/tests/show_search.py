import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]; rows.sort(key=lambda r: -r['J']); top = int(sys.argv[2]) if len(sys.argv) > 2 else 8
print(len(rows), 'configs; top by objective J (dyn score - 3 x false-trigger rate - static miss rate):')
for r in rows[:top]:
    d, i, a = r['dyn'], r['idle'], r['approach']; p = r['params']
    print(f"J {r['J']:.3f} | val+train {d['n']} clips: hit {d['hit']} ({d['hit'] / d['n']:.0%}) clean {d['clean']} wrong events {d['wrong_events']} none {d['none']} | idle false {i['seqs_with_false_dynamic']}/{i['n']} static ok {i['static_right']}/{i['n']} | approach false {a['seqs_with_false_dynamic']}/{a['n']}")
    print('    ', {k: v for k, v in p.items()})
