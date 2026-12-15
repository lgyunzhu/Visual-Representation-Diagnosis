"""Loading cached features, GT state and actions; building (frame -> action chunk) training sets.

Frame/action pairing (see phase0/README.md, section 1): obs[t] is the observation produced by actions[t] (i.e. it
shows sim state states[t+1]), so the action to take FROM obs[t] is actions[t+1]. A training sample
for frame t (t = 0..T-2, the valid frames) is the chunk actions[t+1 : t+1+K], padded at the end by
repeating the last action.
"""
import os
import numpy as np
import h5py
import torch

from .common import TASKS, hdf5_path, FEAT_DIR, GT_DIR, CAMERAS, load_json
from .gt import GROUPS


def load_actions(task, demo):
    with h5py.File(hdf5_path(task), "r") as f:
        return f["data"][f"demo_{demo}"]["actions"][:].astype(np.float32)


def action_chunks(actions, K):
    """actions [T,7] -> chunks [T-1, K, 7] for valid frames t=0..T-2 (targets actions[t+1:t+1+K])."""
    T = len(actions)
    idx = np.arange(T - 1)[:, None] + 1 + np.arange(K)[None]
    idx = np.minimum(idx, T - 1)
    return actions[idx]


def load_feats(enc, task, demo, use_glob=False):
    z = np.load(os.path.join(FEAT_DIR, enc, f"{task}_{demo}.npz"))
    grid = np.stack([z[f"{c}_grid"] for c in CAMERAS], 1)        # [T, 2, 64, D] fp16
    if use_glob:
        return grid, np.stack([z[f"{c}_glob"] for c in CAMERAS], 1)  # [T, 2, D]
    return grid


def load_gt(task, demo, normed=True):
    z = np.load(os.path.join(GT_DIR, f"{task}_{demo}.npz"))
    sfx = "_norm" if normed else ""
    return {g: z[g + sfx] for g in GROUPS}, {g: z[g + "_mask"] for g in GROUPS}


def gt_concat(task, demo):
    """Oracle input: all normalised GT groups concatenated (masked dims are 0)."""
    gt, _ = load_gt(task, demo)
    return np.concatenate([gt[g] for g in GROUPS], 1).astype(np.float32)


def gt_slices():
    from .gt import group_layout
    L = group_layout(); s = {}; o = 0
    for g in GROUPS:
        s[g] = (o, o + len(L[g])); o += len(L[g])
    return s, o


class ActionNorm:
    """Per-dimension min/max scaling of actions to [-1, 1] (stats from the policy training demos)."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, np.float32); self.hi = np.asarray(hi, np.float32)
        self.mid = (self.hi + self.lo) / 2; self.half = np.maximum((self.hi - self.lo) / 2, 1e-6)

    def norm(self, a):
        return np.clip((a - self.mid) / self.half, -1, 1)

    def denorm(self, a):
        return np.clip(a, -1, 1) * self.half + self.mid

    def state(self):
        return dict(lo=self.lo.tolist(), hi=self.hi.tolist())


def dropped_set():
    p = os.path.join(GT_DIR, "dropped_demos.json")
    if not os.path.exists(p):
        return set()
    return {(d["task"], d["demo"]) for d in load_json(p)["dropped"]}


def build_split(demos, K, enc=None, kind="visual", tasks=range(len(TASKS)), exclude=frozenset()):
    """Returns dict(x=[N,...] (fp16 tokens or fp32 GT), task=[N], act=[N,K,7] raw, demo_ids=[N,2])."""
    xs, ts, acts, ids = [], [], [], []
    for tid in tasks:
        task = TASKS[tid]
        for d in demos:
            if (task, d) in exclude:
                continue
            a = action_chunks(load_actions(task, d), K)
            x = load_feats(enc, task, d) if kind == "visual" else gt_concat(task, d)
            assert len(x) == len(a), (task, d, len(x), len(a))
            xs.append(x); acts.append(a)
            ts.append(np.full(len(a), tid, np.int64)); ids.append(np.stack([np.full(len(a), tid), np.full(len(a), d)], 1))
    return dict(x=np.concatenate(xs), task=np.concatenate(ts), act=np.concatenate(acts), ids=np.concatenate(ids))
