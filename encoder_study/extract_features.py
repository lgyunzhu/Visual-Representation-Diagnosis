# Frozen-encoder features for every frame of every demo (agentview + eye-in-hand). GPU.
import os, torch; torch.set_num_threads(int(os.environ.get('ENC_THREADS', '16'))) if os.environ.get('E442_DEVICE') == 'cpu' else None
import os, sys, time, numpy as np
from common import *
enc_names = sys.argv[1].split(',') if len(sys.argv) > 1 else list(ENCODERS)
for en in enc_names:
    enc = Encoder(en, device=os.environ.get('E442_DEVICE', 'cuda')); os.makedirs(f"{FEAT}/{en}", exist_ok=True)
    for task in TASKS:
        out = f"{FEAT}/{en}/{task}.npz"
        if os.path.exists(out): print('skip', out); continue
        t0 = time.time(); f, demos = load_demo_list(task)
        R = {k: [] for k in ['demo', 'frame', 'agent_cls', 'agent_pm', 'eih_cls', 'eih_pm', 'joint_pos', 'gripper_qpos', 'ee_pos', 'actions']}
        for di, d in enumerate(demos):
            g = f[f'data/{d}']; T = g['actions'].shape[0]
            a = upright(g['obs/agentview_rgb'][()]); e = upright(g['obs/eye_in_hand_rgb'][()])
            for s in range(0, T, 64):
                c, p = enc(a[s:s + 64]); R['agent_cls'].append(c.cpu().numpy()); R['agent_pm'].append(p.cpu().numpy())
                c, p = enc(e[s:s + 64]); R['eih_cls'].append(c.cpu().numpy()); R['eih_pm'].append(p.cpu().numpy())
            R['demo'].append(np.full(T, di)); R['frame'].append(np.arange(T))
            R['joint_pos'].append(g['obs/joint_states'][()]); R['gripper_qpos'].append(g['obs/gripper_states'][()])
            R['ee_pos'].append(g['obs/ee_pos'][()]); R['actions'].append(g['actions'][()])
        nfr = sum(len(x) for x in R['actions'])
        np.savez(out, **{k: (np.concatenate(v) if k in ('demo', 'frame') else np.concatenate(v).astype(np.float32)) for k, v in R.items()})
        print(f'{en} {task}: {len(demos)} demos, {nfr} frames, {time.time() - t0:.0f}s', flush=True)
