"""MLP policy on the frozen-encoder vector z (per camera: CLS + mean patch; both cameras joined).

Input standardisation: per-dimension mean/std from the ORIGINAL demo features of the policy's seed
(the same stats for every training-data condition), std floored at 10% of the median std.
"""
import os, sys, glob, json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
EXP = os.path.expandvars("$SCRATCH/phase0/exp1")
FEAT = os.path.join(EXP, "data", "feat")
OUTD = os.path.join(EXP, "outputs")


class ZPolicy(nn.Module):
    def __init__(self, D, K=8, width=512, depth=3, n_tasks=10, task_dim=64, dropout=0.1):
        super().__init__()
        self.K = K
        self.register_buffer("z_mean", torch.zeros(D))
        self.register_buffer("z_std", torch.ones(D))
        self.task = nn.Embedding(n_tasks, task_dim)
        layers, d = [], D + task_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, K * 7)

    def standardize(self, z):
        return (z.float() - self.z_mean) / self.z_std

    def forward_std(self, zs, task):
        h = self.trunk(torch.cat([zs, self.task(task)], -1))
        return self.head(h).view(-1, self.K, 7)

    def forward(self, z, task):
        return self.forward_std(self.standardize(z), task)


def demos_for_seed(seed, n=10):
    return list(range(n * seed, n * seed + n))


def load_set(cond, tasks, demos, copies, enc="dinov2", K=8, with_gt=False):
    """Returns z [N,D] fp16, task [N], act [N,K,7] raw, (gt [N,15]). Frame t -> actions[t+1:t+1+K]."""
    from src.data import load_actions, action_chunks
    from src.common import TASKS
    zs, ts, acts, gts = [], [], [], []
    for tid in tasks:
        for d in demos:
            a0 = None
            for c in copies:
                fp = os.path.join(FEAT, enc, cond, f"t{tid}_d{d}_c{c}.npz")
                if not os.path.exists(fp) and cond.startswith("rt"):
                    # retargeted demo failed / task without needed movable object: fall back to the
                    # plain re-render with the original actions (keeps 'original + 2 copies' per demo)
                    fp = os.path.join(FEAT, enc, "rr", f"t{tid}_d{d}_c0.npz")
                f = np.load(fp)
                z = f["z"]
                if "act" in f.files:                  # generated demo with its own actions
                    a = action_chunks(f["act"].astype(np.float32), K)
                else:
                    if a0 is None:
                        a0 = action_chunks(load_actions(TASKS[tid], d), K)
                    a = a0
                assert len(z) == len(a), (cond, tid, d, len(z), len(a))
                zs.append(z); acts.append(a); ts.append(np.full(len(a), tid))
                if with_gt:
                    gts.append(f["gt"])
    out = dict(z=np.concatenate(zs), task=np.concatenate(ts), act=np.concatenate(acts).astype(np.float32))
    if with_gt:
        out["gt"] = np.concatenate(gts)
    return out


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def load_zpolicy(run, device="cpu"):
    ck = torch.load(os.path.join(OUTD, "policies", run, "ckpt.pt"), map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = ZPolicy(ck["model"]["z_mean"].shape[0], K=cfg["K"], width=cfg["width"], depth=cfg["depth"])
    m.load_state_dict(ck["model"]); m.to(device).eval()
    return m, ck["action_norm"], cfg
