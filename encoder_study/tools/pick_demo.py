# Pick (encoder, task) pairs where train-time removal of irrelevant info helped most under large irrelevant-object shifts.
import json, glob, collections, numpy as np
d = collections.defaultdict(dict)
for f in glob.glob('runs/*/result.json'):
    r = json.load(open(f)); p = r.get('perturb') or 'none'
    if r['n_demos'] == 10 and p in ('none', 'irrel_large', 'tinlpP_irrel+irrel_large'):
        d[(r['encoder'], r['task'])].setdefault(p, {})[r['seed']] = r['success_rate']
cand = []
for k, v in d.items():
    if len(v) < 3: continue
    s = sorted(set(v['irrel_large']) & set(v['tinlpP_irrel+irrel_large']))
    if len(s) < 3: continue
    gain = np.mean([v['tinlpP_irrel+irrel_large'][i] - v['irrel_large'][i] for i in s])
    if np.mean(list(v['none'].values())) >= 0.5: cand.append((gain, k))
cand.sort(reverse=True)
for g, k in cand[:8]: print(f'# {g:+.2f} {k}', flush=True)
for g, k in cand[:3]: print(k[0], k[1])
