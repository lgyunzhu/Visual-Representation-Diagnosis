# Aggregate all runs/*/result.json into the pilot summary tables (markdown).
import json, glob, numpy as np, pandas as pd
from common import TASKS, TARGET, FEAT
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
rows = [json.load(open(f)) for f in glob.glob('runs/*/result.json')]
df = pd.DataFrame(rows); df['perturb'] = df.get('perturb', 'none'); df['perturb'] = df['perturb'].fillna('none')
df = df[(df.n_demos == 10) & (~df.get('tag', pd.Series('', index=df.index)).fillna('').str.contains('_n0'))]
df['task_s'] = df.task.str.replace('_', ' ')
out = []
def md(t, title):
    out.append(f'\n### {title}\n'); out.append(t.to_markdown(floatfmt='.2f'))

base = df[df.perturb == 'none']
g = base.groupby(['task_s', 'encoder']).success_rate.agg(['mean', 'std', 'count'])
m = g['mean'].unstack(); m.loc['**MEAN**'] = m.mean()
md(m, 'Baseline success rate (10 demos, 20 eval episodes, mean over seeds)')
md(g['std'].unstack(), 'Baseline std over seeds')
cnt = g['count'].unstack(); out.append(f"\nseeds per cell: min {int(cnt.min().min())}, max {int(cnt.max().max())}\n")

# perturbation: success rate under each perturbation, and drop vs baseline (same encoder, task, seed)
P = df.merge(base[['encoder', 'task', 'seed', 'success_rate']].rename(columns={'success_rate': 'base_sr'}), on=['encoder', 'task', 'seed'], how='left')
P = P[P.perturb != 'none']; P['drop'] = P.base_sr - P.success_rate
if len(P):
    t = P.groupby(['perturb', 'encoder']).success_rate.mean().unstack()
    b = base.groupby('encoder').success_rate.mean(); t.loc['(baseline)'] = b
    md(t, 'Success rate under each intervention (mean over tasks and seeds)')
    d = P.groupby(['perturb', 'encoder'])['drop'].mean().unstack()
    md(d, 'Drop in success rate vs baseline (positive = hurt), mean over tasks and seeds')
    n = P.groupby(['perturb', 'encoder']).size().unstack(); out.append('\nruns per cell:\n'); out.append(n.to_markdown())
    for pb in sorted(P.perturb.unique()):
        d = P[P.perturb == pb].groupby(['task_s', 'encoder'])['drop'].mean().unstack()
        md(d, f'Per-task drop: {pb}')
# INLP bookkeeping: how many directions were removed and how decodable the attribute stayed
I = df[df.perturb.str.startswith('inlp') | df.perturb.str.startswith('rand') | df.perturb.str.startswith('proj')]
I = I[I.encoder.str.startswith('oracle') == False]
if len(I) and 'proj_info' in I:
    rec = []
    for _, r in I.iterrows():
        for b in (r.proj_info if isinstance(r.proj_info, list) else []):
            rec.append(dict(perturb=r.perturb, encoder=r.encoder, block='agent' if b['block'] == 0 else 'eih', removed=b['removed_dirs'],
                            r2_before=b.get('r2_before', np.nan), r2_after=b.get('r2_after', b.get('residual_r2', np.nan))))
    R = pd.DataFrame(rec)
    if len(R):
        md(R.groupby(['perturb', 'encoder'])[['removed', 'r2_before', 'r2_after']].mean(), 'Projection bookkeeping: directions removed per camera block, probe R^2 before/after (mean over tasks, seeds, blocks)')
# probe
try:
    pr = pd.read_csv(f'{FEAT}/probe_results.csv')
    t = pr[pr.view == 'agent_both'].groupby(['attr', 'encoder']).r2.mean().unstack()
    md(t, 'Linear probe R^2 from agentview features (CLS+patch-mean), mean over tasks, test demos 40-49')
    t = pr[pr.view == 'agent_both'].groupby(['attr', 'encoder']).rmse.mean().unstack()
    md(t, 'Linear probe RMSE (m for positions, rad for joints), mean over tasks')
except Exception as e:
    out.append(f'\n(probe csv missing: {e})')
s = '\n'.join(out)
open('SUMMARY_TABLES.md', 'w').write(s); print(s)
df.to_csv('results_all.csv', index=False)
