# encode the 224px perturbed re-renders (pert/<task>.npz) on GPU -> pert/feat_<enc>_<task>.npz (cls + patch mean)
import os, sys, numpy as np, torch
from common import *
OUT = f"{ROOT}/pert"
for en in sys.argv[1].split(','):
    enc = Encoder(en)
    for task in TASKS:
        D = np.load(f"{OUT}/{task}.npz"); F = {}
        for cam in ['agent', 'eih']:
            cs, ps = [], []
            for s in range(0, len(D[cam]), 64):
                with torch.no_grad(): c, p = enc(D[cam][s:s + 64])
                cs.append(c.float().cpu().numpy()); ps.append(p.float().cpu().numpy())
            F[f'{cam}_cls'] = np.concatenate(cs); F[f'{cam}_pm'] = np.concatenate(ps)
        np.savez(f"{OUT}/feat_{en}_{task}.npz", **F); print('encoded', en, task, len(D['demo']), flush=True)
    del enc; torch.cuda.empty_cache()
