# "Decodable" column, fixed: irrelevant objects barely move in the demos, so their low probe R^2 says nothing.
# Here we re-render demo frames with irrelevant objects randomly displaced (xy ~ N(0, SIG)), so every object position
# varies, then fit ridge probes from frozen features. CPU ONLY (OSMesa rendering, CPU encoders) - never touches a GPU.
#   python probe_perturbed.py render   -> pert/<task>.npz  (images + true object positions), one process per task
#   python probe_perturbed.py encode   -> pert/feat_<enc>_<task>.npz
#   python probe_perturbed.py probe    -> pert/probe_perturbed.csv + summary
import os, sys, time, numpy as np
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('MUJOCO_GL', 'osmesa'); os.environ.setdefault('PYOPENGL_PLATFORM', 'osmesa')
from common import *
OUT = f"{ROOT}/pert"; os.makedirs(OUT, exist_ok=True)
STRIDE, SIG = 8, 0.04


def render_task(task):
    out = f"{OUT}/{task}.npz"
    if os.path.exists(out): return
    import torch; torch.set_num_threads(1)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    b = benchmark.get_benchmark_dict()['libero_goal'](); t = b.get_task(TASKS.index(task))
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file),
                             camera_heights=RES, camera_widths=RES)
    env.reset(); rng = np.random.default_rng(TASKS.index(task))
    irr = irrelevant(task); f, demos = load_demo_list(task)
    R = {k: [] for k in ['demo', 'frame', 'agent', 'eih'] + [f'{o}_pos' for o in OBJS]}
    t0 = time.time()
    for di, d in enumerate(demos):
        states = f[f'data/{d}/states'][()]
        for fi in range(0, len(states), STRIDE):
            env.sim.set_state_from_flattened(states[fi])
            for o in irr:
                q = env.sim.data.get_joint_qpos(f'{o}_joint0').copy(); q[:2] += rng.normal(0, SIG, 2)
                env.sim.data.set_joint_qpos(f'{o}_joint0', q)
            env.sim.forward()
            ob = env.env._get_observations(force_update=True)
            R['demo'].append(di); R['frame'].append(fi)
            R['agent'].append(upright(ob['agentview_image'])); R['eih'].append(upright(ob['robot0_eye_in_hand_image']))
            for o in OBJS: R[f'{o}_pos'].append(ob[f'{o}_pos'])
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in R.items()}, irrelevant=np.array(irr))
    print(f'rendered {task}: {len(R["demo"])} frames, {time.time() - t0:.0f}s', flush=True)
    env.close()


def encode_all():
    import torch; torch.set_num_threads(int(os.environ.get('ENC_THREADS', '16')))
    encs = sys.argv[2].split(',') if len(sys.argv) > 2 else list(ENCODERS)
    for en in encs:
        enc = None
        for task in TASKS:
            out = f"{OUT}/feat_{en}_{task}.npz"
            if os.path.exists(out): continue
            if enc is None: enc = Encoder(en, device='cpu')
            D = np.load(f"{OUT}/{task}.npz"); t0 = time.time(); F = {}
            for cam in ['agent', 'eih']:
                cs, ps = [], []
                for s in range(0, len(D[cam]), 64):
                    with torch.no_grad():
                        c, p = enc(D[cam][s:s + 64]); cs.append(c.numpy()); ps.append(p.numpy())
                F[f'{cam}_cls'] = np.concatenate(cs); F[f'{cam}_pm'] = np.concatenate(ps)
            np.savez(out, **F); print(f'encoded {en} {task}: {len(D["demo"])} frames {time.time() - t0:.0f}s', flush=True)


def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1.0):
    # standardized X, centered Y -> the intercept (= train mean of Y) is not penalized
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ym = Ytr.mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - ym)); P = Xte @ W + ym
    return 1 - ((P - Yte) ** 2).sum() / ((Yte - Ytr.mean(0)) ** 2).sum(), np.sqrt(((P - Yte) ** 2).sum(1).mean())


def _fit_eval_all_lams(Xtr, Ytr, Xva, Yva, lams):
    """Ridge for many lambdas from one eigendecomposition. X standardized on train, Y centered on train."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd
    ym = Ytr.mean(0); evals, V = np.linalg.eigh(Xtr.T @ Xtr); B = V.T @ (Xtr.T @ (Ytr - ym)); XvV = Xva @ V
    out = []
    for lam in lams:
        P = XvV @ (B / (evals + lam)[:, None]) + ym
        out.append((1 - ((P - Yva) ** 2).sum() / ((Yva - Ytr.mean(0)) ** 2).sum(), np.sqrt(((P - Yva) ** 2).sum(1).mean())))
    return out


def ridge_cv(Xtr, Ytr, Xte, Yte, groups, lams=(1, 10, 100, 1000, 10000)):
    """Pick lambda by 5-fold CV grouped by demo id, refit on all train demos, report test R^2 / RMSE."""
    cv = np.zeros(len(lams))
    for k in range(5):
        va = (groups % 5) == k
        cv += [r for r, _ in _fit_eval_all_lams(Xtr[~va], Ytr[~va], Xtr[va], Ytr[va], lams)]
    best = int(np.argmax(cv))
    r2, rmse = _fit_eval_all_lams(Xtr, Ytr, Xte, Yte, [lams[best]])[0]
    return r2, rmse, lams[best]


def probe_all():
    import pandas as pd
    rows = []
    for en in ENCODERS:
        for task in TASKS:
            D = np.load(f"{OUT}/{task}.npz"); F = np.load(f"{OUT}/feat_{en}_{task}.npz")
            tr, te = D['demo'] < 40, D['demo'] >= 40
            groups = {'irrelevant_obj_pos': irrelevant(task)}
            if TARGET[task]: groups['target_obj_pos'] = [TARGET[task]]
            for g, objs in groups.items():
                Y = np.concatenate([D[f'{o}_pos'] for o in objs], 1)
                for view, X in [('agent_both', np.c_[F['agent_cls'], F['agent_pm']]),
                                ('agent+eih', np.c_[F['agent_cls'], F['agent_pm'], F['eih_cls'], F['eih_pm']])]:
                    r2, rmse, lam = ridge_cv(X[tr], Y[tr], X[te], Y[te], D['demo'][tr])
                    rows.append(dict(encoder=en, task=task, attr=g, view=view, r2=r2, rmse=rmse, lam=lam, n=len(Y)))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/probe_perturbed.csv", index=False)
    pd.set_option('display.width', 200)
    print(df.groupby(['attr', 'view', 'encoder'])[['r2', 'rmse']].mean().round(3))
    print(df[(df.view == 'agent_both') & (df.attr == 'irrelevant_obj_pos')].pivot(index='task', columns='encoder', values='r2').round(2))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'render':
        from multiprocessing import Pool
        with Pool(int(os.environ.get('RENDER_PROCS', '10'))) as p: p.map(render_task, TASKS)
    elif cmd == 'encode': encode_all()
    elif cmd == 'probe': probe_all()
