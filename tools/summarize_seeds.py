import json, glob, collections
d = collections.defaultdict(list)
for f in glob.glob('/w/runs/*_s224*/result.json'):
    x = json.load(open(f))
    if x['perturb'] == 'none' and x['tag'] == '_s224lp':
        k = (x['encoder'], 'LP-ObjLayout', 'all'); d[k] += [l['success'] for l in x['lp']]; continue
    d[(x['encoder'], x['tag'].replace('_s224', '') or 'base', x['seed'])].append((x['task'], x['success_rate'], x['n_eval']))
for k in sorted(d):
    v = d[k]
    if k[1] == 'LP-ObjLayout': print(*k, f'{sum(v)/len(v):.3f}', f'n_ep={len(v)}')
    else: print(*k, f'{sum(s for _, s, _ in v)/len(v):.3f}', f'tasks={len(v)}')
