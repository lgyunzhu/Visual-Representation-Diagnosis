"""Unified visual policy (vision only, no proprioception) and the shared trunk/head.

tokens [B, 2 cams, 64, D]
  -> fixed per-channel standardisation (train-set mean/std buffers; an invertible affine map)
  -> Linear(D, 256) + learned camera embedding [2,256] + learned position embedding [64,256]
  -> attention pooling: Q=8 fixed learned queries (NOT task-conditioned), 8-head MHA over the 128 tokens
  -> LayerNorm, flatten (8*256=2048)
  -> concat task embedding nn.Embedding(10,128)                                  (2176)
  -> Trunk: 3 x [Linear(.,1024) -> LayerNorm -> GELU -> Dropout(0.1)]
  -> head Linear(1024, K*7), K=8 action chunk in normalised [-1,1] action space.
"""
import torch
import torch.nn as nn

D_MODEL, N_QUERIES, TASK_DIM, TRUNK_WIDTH, TRUNK_DEPTH = 256, 8, 128, 1024, 3


class Trunk(nn.Module):
    def __init__(self, d_in, width=TRUNK_WIDTH, depth=TRUNK_DEPTH, dropout=0.1, K=8, act_dim=7):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, K * act_dim)
        self.K, self.act_dim = K, act_dim

    def forward(self, x):
        return self.head(self.body(x)).view(-1, self.K, self.act_dim)


class AttnPool(nn.Module):
    def __init__(self, d=D_MODEL, n_queries=N_QUERIES, heads=8, dropout=0.0):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):                                   # x [B, N, d]
        q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
        out, w = self.attn(q, x, x, need_weights=False)
        return self.ln(out)                                 # [B, Q, d]


class VisualPolicy(nn.Module):
    def __init__(self, feat_dim, n_tasks=10, K=8, dropout=0.1, n_cams=2, n_tok=64):
        super().__init__()
        self.register_buffer("tok_mean", torch.zeros(feat_dim))
        self.register_buffer("tok_std", torch.ones(feat_dim))
        self.proj = nn.Linear(feat_dim, D_MODEL)
        self.cam_emb = nn.Parameter(torch.randn(n_cams, 1, D_MODEL) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tok, D_MODEL) * 0.02)
        self.pool = AttnPool()
        self.task_emb = nn.Embedding(n_tasks, TASK_DIM)
        self.drop = nn.Dropout(dropout)
        self.trunk = Trunk(N_QUERIES * D_MODEL + TASK_DIM, dropout=dropout, K=K)

    def set_token_stats(self, mean, std):
        self.tok_mean.copy_(mean); self.tok_std.copy_(std.clamp_min(1e-6))

    def forward(self, tokens, task):                       # tokens [B,2,64,D] (any float dtype)
        x = (tokens.float() - self.tok_mean) / self.tok_std
        x = self.proj(x) + self.cam_emb + self.pos_emb      # [B,2,64,256]
        x = x.flatten(1, 2)                                 # [B,128,256]
        z = self.pool(self.drop(x)).flatten(1)              # [B, 2048]
        return self.trunk(torch.cat([z, self.task_emb(task)], 1))
