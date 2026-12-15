"""State-input MLP policies for the activation experiment (arms A0, A1, A2, A3, A1b).

Policy: input = selected columns of the raw state (RAW_LAYOUT) -> standardize (per-dim mean/std from the
training frames, std floored at 10% of the median std over the arm's input dims) -> optional per-task
input mask (arm A2) -> concat task embedding (10 x 128) -> 3 x [Linear(512) LayerNorm GELU Dropout(0.1)]
-> Linear(8*7): chunk of the next 8 actions in [-1, 1] (min/max action normalization), L1 loss.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from .common import RAW_LAYOUT, OBJ_NAMES, ROLES

ARMS = {
    # A0: standard oracle (clock available)
    "A0": ["joints", "ee_pos", "ee_rot6d", "grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    # A1: no clock (no joints, no absolute ee position)
    "A1": ["ee_rot6d", "grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    # A1b: A1 without ee_rot6d (only run if A1 fails and rot6d is suspected to act as a clock)
    "A1b": ["grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    # A2 (added post hoc, see README section 2.2): A1 but only the rel vectors of the task's NEEDED objects (others zeroed per task)
    "A2": ["ee_rot6d", "grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    # A2p / A2g (post-hoc splits of A2): rel of the picked object only / of the goal object only
    "A2p": ["ee_rot6d", "grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    "A2g": ["ee_rot6d", "grip_open", "artic"] + [f"rel_{o}" for o in OBJ_NAMES],
    # A3: clock only, no object information
    "A3": ["joints", "ee_pos", "ee_rot6d", "grip_open", "artic"],
}
TASK_MASKED_ARMS = {"A2": "needed", "A2p": "picked", "A2g": "goal"}


def arm_columns(arm):
    groups = ARMS[arm]
    cols = [i for i, g in enumerate(RAW_LAYOUT) if g in groups]
    names = [RAW_LAYOUT[i] for i in cols]
    return np.array(cols), names


def arm_task_mask(arm, n_tasks=10):
    """[n_tasks, D] 0/1 mask applied after standardization (all ones except task-masked arms)."""
    cols, names = arm_columns(arm)
    m = np.ones((n_tasks, len(cols)), np.float32)
    if arm in TASK_MASKED_ARMS:
        for t in range(n_tasks):
            kind = TASK_MASKED_ARMS[arm]
            need = set(ROLES[t]["needed"]) if kind == "needed" else {ROLES[t][kind]} - {None}
            for j, g in enumerate(names):
                if g.startswith("rel_") and g[4:] not in need:
                    m[t, j] = 0.0
    return m


def rel_columns_in_arm(arm, obj=None):
    """Indices (within the arm's input) of rel entries (of one object, or all)."""
    _, names = arm_columns(arm)
    return np.array([j for j, g in enumerate(names) if g.startswith("rel_") and (obj is None or g == f"rel_{obj}")], int)


class StatePolicy(nn.Module):
    def __init__(self, arm, D, K=8, width=512, depth=3, n_tasks=10, task_dim=128, dropout=0.1):
        super().__init__()
        self.arm, self.K = arm, K
        self.register_buffer("x_mean", torch.zeros(D))
        self.register_buffer("x_std", torch.ones(D))
        self.register_buffer("task_mask", torch.as_tensor(arm_task_mask(arm, n_tasks)))
        self.task = nn.Embedding(n_tasks, task_dim)
        layers, d = [], D + task_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, K * 7)

    def set_stats(self, mean, std, floor_frac=0.1):
        std = np.asarray(std, np.float64)
        floor = floor_frac * np.median(std)
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(np.maximum(std, floor), dtype=torch.float32))
        return float(floor)

    def forward(self, x, task):
        """x: [B, D] arm inputs in physical units; task: [B] long."""
        xs = (x.float() - self.x_mean) / self.x_std * self.task_mask[task]
        h = self.trunk(torch.cat([xs, self.task(task)], -1))
        return self.head(h).view(-1, self.K, 7)


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
