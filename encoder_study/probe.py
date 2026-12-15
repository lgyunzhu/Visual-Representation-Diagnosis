# Linear (ridge) probes: frozen feature -> state attribute, per task, per encoder. Split: demos 0-39 train, 40-49 test.
import sys, numpy as np, pandas as pd
from common import *
encs = sys.argv[1].split(',') if len(sys.argv) > 1 else list(ENCODERS)


from probe_perturbed import ridge_r2, ridge_cv  # fixed ridge (unpenalized intercept) + 5-fold CV over demos


rows = []
for en in encs:
    for task in TASKS:
        F = np.load(f"{FEAT}/{en}/{task}.npz"); S = np.load(f"{STATE}/{task}.npz")
        assert (F['demo'] == S['demo']).all() and (F['frame'] == S['frame']).all()
        tr, te = F['demo'] < 40, F['demo'] >= 40
        tgt = TARGET[task]
        attrs = {'eef_pos': S['eef_pos'], 'joint_pos': S['joint_pos'], 'gripper': S['gripper_qpos']}
        if tgt: attrs['target_obj_pos'] = S[f'{tgt}_pos']
        others = [o for o in OBJS if o != tgt]
        attrs['other_obj_pos'] = np.concatenate([S[f'{o}_pos'] for o in others], 1)
        for view in ['agent_both']:
            X = np.c_[F['agent_cls'], F['agent_pm']] if view == 'agent_both' else F[view]
            for an, Y in attrs.items():
                r2, rmse, lam = ridge_cv(X[tr], Y[tr], X[te], Y[te], F['demo'][tr])
                rows.append(dict(encoder=en, task=task, view=view, attr=an, r2=r2, rmse=rmse, lam=lam))
df = pd.DataFrame(rows); df.to_csv(f"{FEAT}/probe_results_cv.csv", index=False)
pd.set_option('display.width', 200)
print(df.groupby(['encoder', 'view', 'attr'])[['r2', 'rmse']].mean().round(3))
print('\nper-task target_obj_pos R2 (agent_both):')
print(df[(df.attr == 'target_obj_pos') & (df.view == 'agent_both')].pivot(index='task', columns='encoder', values='r2').round(3))
print('\nper-task other_obj_pos R2 (agent_both):')
print(df[(df.attr == 'other_obj_pos') & (df.view == 'agent_both')].pivot(index='task', columns='encoder', values='r2').round(3))
