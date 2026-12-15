# Dose-response: number of removed feature directions vs BC success, INLP (probe directions) vs random directions.
#   python plot_dose_response.py <runs_dir> [<runs_dir> ...]  -> dose.csv, dose.png (next to this script)
import sys, os, re, json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

rows = []
for d in sys.argv[1:]:
    for f in glob.glob(f'{d}/*/result.json'):
        r = json.load(open(f))
        if r.get('n_demos') != 10: continue
        pb = r.get('perturb') or 'none'
        m = re.match(r'(inlp|rand)(\d*)_(target|eef)$', pb)
        if pb == 'none': kinds = [('inlp', 'target'), ('rand', 'target'), ('inlp', 'eef'), ('rand', 'eef')]; dims = 0
        elif m:
            kinds = [(m[1], m[3])]
            pi = r.get('proj_info'); dims = sum(b['removed_dirs'] for b in pi) if isinstance(pi, list) else np.nan
        else: continue
        if r['encoder'].startswith('oracle'): continue
        for k, a in kinds:
            rows.append(dict(encoder=r['encoder'], task=r['task'], seed=r['seed'], kind=k, attr=a,
                             level=(m[2] or 'auto') if m else '0', dims=dims, sr=r['success_rate'], src=f))
df = pd.DataFrame(rows).drop_duplicates(['encoder', 'task', 'seed', 'kind', 'attr', 'level'])
# target perturbations only make sense on tasks with a target object; restrict baselines to the same tasks
tasks_t = set(df[(df.attr == 'target') & (df.level != '0')].task)
df = df[(df.attr != 'target') | df.task.isin(tasks_t)]
out = os.path.dirname(os.path.abspath(__file__))
df.drop(columns='src').to_csv(f'{out}/dose.csv', index=False)

g = df.groupby(['encoder', 'attr', 'kind', 'level']).agg(dims=('dims', 'mean'), sr=('sr', 'mean'), se=('sr', 'sem'), n=('sr', 'size')).reset_index()
g = g.sort_values('dims')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(g.round(3).to_string(index=False))

encs = sorted(g.encoder.unique()); attrs = ['target', 'eef']
fig, ax = plt.subplots(len(attrs), len(encs), figsize=(3.6 * len(encs), 3.2 * len(attrs)), sharey=True, squeeze=False)
for i, a in enumerate(attrs):
    for j, e in enumerate(encs):
        for k, c in [('inlp', '#c0392b'), ('rand', '#7f8c8d')]:
            s = g[(g.encoder == e) & (g.attr == a) & (g.kind == k)].sort_values('dims')
            ax[i, j].errorbar(s.dims, s.sr, yerr=s.se, color=c, marker='o', ms=4, capsize=2,
                              label='probe (INLP) dirs' if k == 'inlp' else 'random dirs')
        ax[i, j].set_title(f'{e} — remove {a} info', fontsize=9); ax[i, j].grid(alpha=.3)
        if i == len(attrs) - 1: ax[i, j].set_xlabel('# removed feature directions (both cams)')
    ax[i, 0].set_ylabel('success rate')
ax[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{out}/dose.png', dpi=150); print('saved', f'{out}/dose.png')
