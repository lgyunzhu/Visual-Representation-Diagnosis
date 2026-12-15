"""Attribute probes on frozen tokens.

AttnLinearProbe: learned attention pooling over the 2x64 tokens with a few learned queries, whose
VALUES ARE THE RAW TOKENS (identity value map) so the pooled vector z is a convex combination of
tokens; the query outputs are averaged (still convex), then ONE linear layer:  y = W_std((z-mu)/sigma)+b.
The equivalent weight in RAW token space is W = W_std * diag(1/sigma) (returned by `raw_W()`), so
projecting the row space of W out of every token removes exactly what this readout uses:
W z' = sum_i a_i W x_i' = 0 for any attention weights a.

AttnMLPProbe: same pooling, MLP head (upper-bound reference).
Ridge on `glob` (2 cams concatenated): "global-feature-only" linear reference.
R2: per-dimension R^2 on normalised targets, averaged over the valid dims of a group.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnPoolRaw(nn.Module):
    def __init__(self, D, n_queries=4, d_key=128, n_cams=2, n_tok=64):
        super().__init__()
        self.key = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d_key))
        self.pos = nn.Parameter(torch.randn(1, n_cams * n_tok, d_key) * 0.02)
        self.q = nn.Parameter(torch.randn(n_queries, d_key) * 0.02)
        self.scale = d_key ** -0.5

    def forward(self, x):                                  # x [B, N, D] raw tokens
        k = self.key(x) + self.pos                         # [B, N, dk]
        a = torch.softmax(torch.einsum("qd,bnd->bqn", self.q, k) * self.scale, -1)   # [B, Q, N]
        z = torch.einsum("bqn,bnd->bqd", a, x).mean(1)     # convex combination of raw tokens [B, D]
        return z, a


class AttnLinearProbe(nn.Module):
    def __init__(self, D, out_dim, n_queries=4):
        super().__init__()
        self.pool = AttnPoolRaw(D, n_queries)
        self.register_buffer("mu", torch.zeros(D)); self.register_buffer("sigma", torch.ones(D))
        self.lin = nn.Linear(D, out_dim)

    def set_stats(self, mu, sigma):
        self.mu.copy_(mu); self.sigma.copy_(sigma.clamp_min(1e-6))

    def forward(self, tokens):                             # [B, 2, 64, D]
        x = tokens.float().flatten(1, 2)
        z, _ = self.pool(x)
        return self.lin((z - self.mu) / self.sigma)

    def raw_W(self):
        return (self.lin.weight / self.sigma[None]).detach()   # [out, D]


class AttnMLPProbe(AttnLinearProbe):
    def __init__(self, D, out_dim, n_queries=4, hidden=512):
        super().__init__(D, out_dim, n_queries)
        self.lin = nn.Sequential(nn.Linear(D, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def raw_W(self):
        raise NotImplementedError


def token_stats(X, n=4000, seed=0, transform=None):
    """Per-channel mean/std over tokens of a random subset of frames. X: [N,2,64,D] tensor."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:n].to(X.device)
    t = X[idx].float()
    if transform is not None:
        t = transform(t)
    t = t.flatten(0, 2)
    return t.mean(0), t.std(0)


def masked_mse(pred, y, m):
    return (((pred - y) ** 2) * m).sum() / m.sum().clamp_min(1)


def train_probe(model, Xtr, Ytr, Mtr, steps=4000, bs=256, lr=1e-3, wd=1e-4, seed=0, device="cuda",
                intervention=None, log_every=0):
    """Xtr fp16 tensor [N,2,64,D] (on device), Ytr [N,out] normalised targets, Mtr [N,out] masks."""
    torch.manual_seed(seed)
    model.to(device).train()
    mu, sd = token_stats(Xtr, seed=seed)
    if intervention is not None:
        # stats of the projected tokens, but the std is floored at 1e-3 x the UNPROJECTED std: otherwise
        # float32 rounding residuals (~1e-7, a deterministic function of x) in projected-out channels get
        # standardised to unit variance and leak the removed information (found in the fake-data test).
        mu_p, sd_p = token_stats(Xtr, seed=seed, transform=intervention)
        mu, sd = mu_p, torch.maximum(sd_p, 1e-3 * sd)
    model.set_stats(mu.to(device), sd.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = Xtr.shape[0]
    for it in range(steps):
        idx = torch.randint(0, N, (bs,), generator=g).to(device)
        x = Xtr[idx]
        if intervention is not None:
            x = intervention(x.float())
        loss = masked_mse(model(x), Ytr[idx], Mtr[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if log_every and it % log_every == 0:
            print(f"  probe it {it} loss {loss.item():.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs=1024, intervention=None):
    out = []
    for i in range(0, X.shape[0], bs):
        x = X[i:i + bs]
        if intervention is not None:
            x = intervention(x.float())
        out.append(model(x).float())
    return torch.cat(out)


def r2_per_dim(pred, y, m, min_std=0.0):
    """pred,y,m numpy [N,d]. Returns per-dim R2 (nan where the dim is masked / ~constant)."""
    r2 = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        sel = m[:, j] > 0
        if sel.sum() < 2:
            continue
        yt = y[sel, j]; yp = pred[sel, j]
        sst = ((yt - yt.mean()) ** 2).sum()
        if yt.std() <= min_std or sst <= 0:
            continue
        r2[j] = 1 - ((yt - yp) ** 2).sum() / sst
    return r2


def r2_report(pred, y, m, task_ids, n_tasks=10, min_std=0.05):
    """Pooled R2 over all val frames + per-task R2 (dims with within-task std < min_std, in normalised
    units, are excluded from that task's average because R2 is undefined for ~constant targets)."""
    pooled = r2_per_dim(pred, y, m)
    rep = dict(pooled=float(np.nanmean(pooled)) if np.isfinite(pooled).any() else float("nan"),
               pooled_per_dim=pooled.tolist(), per_task={}, per_task_ndims={})
    for t in range(n_tasks):
        s = task_ids == t
        r = r2_per_dim(pred[s], y[s], m[s], min_std=min_std)
        rep["per_task"][t] = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
        rep["per_task_ndims"][t] = int(np.isfinite(r).sum())
    return rep


def ridge_fit_predict(Xtr, Ytr, Mtr, Xva, lambdas=(1e-2, 1e-1, 1, 10, 100, 1000), inner_frac=0.2, seed=0):
    """Ridge regression on standardised global features; lambda chosen on an inner split of the
    probe-train frames (masked dims handled by fitting on rows where the dim is valid -> we fit
    each output with all rows but zero-weight masked targets via per-dim solve)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd; B = (Xva - mu) / sd
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(A)); n_in = int(len(A) * inner_frac)
    iv, it = perm[:n_in], perm[n_in:]

    def solve(Xa, Ya, Ma, lam):
        W = np.zeros((Xa.shape[1] + 1, Ya.shape[1]))
        Xa1 = np.concatenate([Xa, np.ones((len(Xa), 1))], 1)
        for j in range(Ya.shape[1]):
            s = Ma[:, j] > 0
            if s.sum() < 10:
                continue
            X_ = Xa1[s]; G = X_.T @ X_ + lam * np.eye(X_.shape[1]); G[-1, -1] -= lam
            W[:, j] = np.linalg.solve(G, X_.T @ Ya[s, j])
        return W

    best, best_l = -np.inf, None
    for lam in lambdas:
        W = solve(A[it], Ytr[it], Mtr[it], lam)
        P = np.concatenate([A[iv], np.ones((len(iv), 1))], 1) @ W
        sc = np.nanmean(r2_per_dim(P, Ytr[iv], Mtr[iv]))
        if sc > best:
            best, best_l = sc, lam
    W = solve(A, Ytr, Mtr, best_l)
    return np.concatenate([B, np.ones((len(B), 1))], 1) @ W, best_l
