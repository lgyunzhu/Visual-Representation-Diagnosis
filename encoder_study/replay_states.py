# Replay stored sim states through the LIBERO env to get per-frame object / robot ground truth. CPU only.
import os, sys, numpy as np, h5py
os.environ.setdefault('MUJOCO_GL', 'egl')
from common import *
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
os.makedirs(STATE, exist_ok=True)
b = benchmark.get_benchmark_dict()['libero_goal']()
tasks = sys.argv[1:] or TASKS
for ti, task in enumerate(TASKS):
    if task not in tasks: continue
    out = f"{STATE}/{task}.npz"
    if os.path.exists(out): print('skip', task); continue
    t = b.get_task(ti); assert t.name == task
    bddl = os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128); env.reset()
    f, demos = load_demo_list(task)
    keys = ['demo', 'frame'] + [f'{o}_pos' for o in OBJS] + [f'{o}_quat' for o in OBJS] + ['eef_pos', 'eef_quat', 'joint_pos', 'gripper_qpos']
    rec = {k: [] for k in keys}
    for di, d in enumerate(demos):
        states = f[f'data/{d}/states'][()]
        for fi, st in enumerate(states):
            env.sim.set_state_from_flattened(st); env.sim.forward()
            o = env.env._get_observations(force_update=True)
            rec['demo'].append(di); rec['frame'].append(fi)
            for ob in OBJS:
                rec[f'{ob}_pos'].append(o[f'{ob}_pos']); rec[f'{ob}_quat'].append(o[f'{ob}_quat'])
            rec['eef_pos'].append(o['robot0_eef_pos']); rec['eef_quat'].append(o['robot0_eef_quat'])
            rec['joint_pos'].append(o['robot0_joint_pos']); rec['gripper_qpos'].append(o['robot0_gripper_qpos'])
    np.savez(out, **{k: np.asarray(v) for k, v in rec.items()})
    print('done', task, len(rec['demo']), 'frames', flush=True)
    env.close()
