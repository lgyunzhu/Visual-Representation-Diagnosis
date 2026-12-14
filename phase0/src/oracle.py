"""Oracle policy: GT attribute groups (normalised, concatenated) + task embedding -> the same trunk
(width/depth) and action-chunk head as the visual policy. `mask_groups` zeroes whole groups at the
input (for later "Needed" ablations)."""
import torch
import torch.nn as nn

from .policy import Trunk, TASK_DIM
from .data import gt_slices


class OraclePolicy(nn.Module):
    def __init__(self, n_tasks=10, K=8, dropout=0.1, mask_groups=()):
        super().__init__()
        self.slices, self.in_dim = gt_slices()
        self.task_emb = nn.Embedding(n_tasks, TASK_DIM)
        self.trunk = Trunk(self.in_dim + TASK_DIM, dropout=dropout, K=K)
        m = torch.ones(self.in_dim)
        self.register_buffer("input_mask", m)
        self.set_mask_groups(mask_groups)

    def set_mask_groups(self, groups):
        m = torch.ones(self.in_dim, device=self.input_mask.device)
        for g in groups:
            a, b = self.slices[g]
            m[a:b] = 0.0
        self.input_mask.copy_(m)
        self.mask_groups = tuple(groups)

    def forward(self, gt, task):
        return self.trunk(torch.cat([gt * self.input_mask, self.task_emb(task)], 1))
