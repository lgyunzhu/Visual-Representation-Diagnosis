# Counterfactual data augmentation: re-render the first ND demos of every task with the task-irrelevant objects randomly
# displaced (actions are unchanged, since those objects play no role in the task), then encode with every encoder.
# GPU node (EGL). Two stages so the encoders load once:
#   python render_counterfactual.py render <task> <name> <K> <SIG>   -> $AUG_TMP/<task>_<name>.npz (images)   [one process per task]
#   python render_counterfactual.py encode <name>                    -> $AUG_OUT/<enc>/<task>_<name>.npz (cls feats)
# name e.g. irr4 (K=4 layouts per frame, SIG=0.05 m) or ctl1 (K=1, SIG=0: plain re-render, controls for render-vs-stored
# image differences and, repeated, for the extra sample count).
import os, sys, time, numpy as np
from common import *
STRIDE, ND = int(os.environ.get('AUG_STRIDE', '2')), int(os.environ.get('AUG_ND', '10'))  # rr (strong setting): AUG_STRIDE=1 AUG_ND=50, K=1 SIG=0
TMP = os.environ.get('AUG_TMP', '/tmp/aug'); OUTD = os.environ.get('AUG_OUT', f'{ROOT}/aug')
os.makedirs(TMP, exist_ok=True)


def render(task, name, K, SIG):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    b = benchmark.get_benchmark_dict()[SUITE](); t = b.get_task(TASKS.index(task))
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file),
                             camera_heights=RES, camera_widths=RES)
    env.reset(); rng = np.random.default_rng(1000 + TASKS.index(task)); irr = irrelevant(task)
    f, demos = load_demo_list(task); R = {k: [] for k in ['demo', 'frame', 'agent', 'eih']}; t0 = time.time()
    for di, d in enumerate(demos[:ND]):
        states = f[f'data/{d}/states'][()]
        for fi in range(0, len(states), STRIDE):
            for k in range(K):
                env.sim.set_state_from_flattened(states[fi])
                if SIG > 0:
                    for o in irr:
                        q = env.sim.data.get_joint_qpos(f'{o}_joint0').copy(); q[:2] += rng.normal(0, SIG, 2)
                        env.sim.data.set_joint_qpos(f'{o}_joint0', q)
                env.sim.forward()
                ob = env.env._get_observations(force_update=True)
                R['demo'].append(di); R['frame'].append(fi)
                R['agent'].append(upright(ob['agentview_image'])); R['eih'].append(upright(ob['robot0_eye_in_hand_image']))
    np.savez(f'{TMP}/{task}_{name}.npz', **{k: np.asarray(v) for k, v in R.items()})
    print(f'rendered {task} {name}: {len(R["demo"])} images/cam, {time.time() - t0:.0f}s', flush=True); env.close()


def encode(name):
    import torch
    for en in os.environ.get('AUG_ENCS', ','.join(ENCODERS)).split(','):
        enc = Encoder(en); os.makedirs(f'{OUTD}/{en}', exist_ok=True); t0 = time.time()
        for task in TASKS:
            D = np.load(f'{TMP}/{task}_{name}.npz'); F = {}
            for cam in ['agent', 'eih']:
                cs, ps = [], []
                for s in range(0, len(D[cam]), 64):
                    c, pm = enc(D[cam][s:s + 64]); cs.append(c.float().cpu().numpy()); ps.append(pm.float().cpu().numpy())
                F[f'{cam}_cls'] = np.concatenate(cs).astype(np.float32); F[f'{cam}_pm'] = np.concatenate(ps).astype(np.float32)
            np.savez(f'{OUTD}/{en}/{task}_{name}.npz', demo=D['demo'], frame=D['frame'], **F)
        print(f'encoded {en} {name}: {time.time() - t0:.0f}s', flush=True)
        del enc; torch.cuda.empty_cache()


if __name__ == '__main__':
    if sys.argv[1] == 'render': render(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
    else: encode(sys.argv[2])
