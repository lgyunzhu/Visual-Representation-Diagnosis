"""Stage B precheck, B2: how precisely can frozen DINOv2 features give the relative vectors A2 needs?

One decoder for all 7 tasks: features -> [rel of all 7 objects (21), grip_open (1), ee_rot6d (6)] (targets standardized).
Features: "z"    = per camera [CLS, mean of the 8x8 patch grid]       (what an end-to-end MLP policy sees, 1536 / camera)
          "grid" = per camera [CLS, all 64 pooled patch tokens]       (spatial, 49,920 / camera)
Cameras: front (agentview), wrist (eye-in-hand), both.  Heads: linear (ridge, closed form, alpha on the select split)
and MLP (z: Linear-512-GELU-Linear; grid: shared token projection 768->32, flatten, Linear-512-GELU-Linear), Adam,
early stopping on the select split.
Split by source demo: 30-41 train, 42-44 select, 45-49 test (frames of a demo are never on both sides).
Report: per-axis RMSE (cm) and median xy error of the PICKED and GOAL object's rel vector on the test frames, per task, plus R2.
Temporal structure: the best decoder is applied to the Phase 0 cached features of demos 45-49 (real trajectories, no
displacement) and the error of the picked object's rel is split into a per-episode constant part and a within-episode part.
-> reports/b2_decoders.md / .json
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.common import MOVE_TASKS, ROLES, OBJ_NAMES, TASKS, ROOT, REPORTS, STATE_DIR, save_json

B1_DIR = os.path.join(ROOT, "b1")
P0_FEAT = os.path.join(os.environ["SCRATCH"], "phase0/data/derived/features/dinov2")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAMS = {"front": [0], "wrist": [1], "both": [0, 1]}


def feats(grid, glob, kind, cams):
    """grid [N,2,64,D] glob [N,2,D] (fp16 np) -> torch [N, F] fp32 on DEV."""
    g = torch.as_tensor(grid[:, cams]).to(DEV).float(); c = torch.as_tensor(glob[:, cams]).to(DEV).float()
    if kind == "z":
        x = torch.cat([c, g.mean(2)], -1)                       # [N, ncam, 2D]
    else:
        x = torch.cat([c[:, :, None], g], 2)                    # [N, ncam, 65, D]
    return x


def load_b1():
    G, C, Y, T, Dm = [], [], [], [], []
    for tid in MOVE_TASKS:
        f = np.load(os.path.join(B1_DIR, f"feat_task{tid}.npz")); z = np.load(os.path.join(B1_DIR, f"frames_task{tid}.npz"))
        G.append(f["grid"]); C.append(f["glob"])
        Y.append(np.concatenate([z["rel"].reshape(len(z["rel"]), -1), z["grip_open"], z["ee_rot6d"]], 1))
        T.append(np.full(len(z["rel"]), tid)); Dm.append(z["demo"])
    return np.concatenate(G), np.concatenate(C), np.concatenate(Y).astype(np.float32), np.concatenate(T), np.concatenate(Dm)


def ridge_fit(X, Y, Xs, Ys, alphas=(1e0, 1e1, 1e2, 1e3, 1e4, 1e5)):
    """Dual-form ridge on standardized X. Returns predictor fn and chosen alpha."""
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
    Xn = (X - mu) / sd; Xsn = (Xs - mu) / sd
    K = Xn @ Xn.T; Ks = Xsn @ Xn.T
    ym = Y.mean(0)
    best = None
    for a in alphas:
        A = torch.linalg.solve(K + a * torch.eye(len(K), device=DEV), Y - ym)
        err = ((Ks @ A + ym - Ys) ** 2).mean().item()
        if best is None or err < best[0]:
            best = (err, a)
    a = best[1]
    Xall = torch.cat([Xn, Xsn]); Yall = torch.cat([Y, Ys]); ym = Yall.mean(0)
    A = torch.linalg.solve(Xall @ Xall.T + a * torch.eye(len(Xall), device=DEV), Yall - ym)
    W = Xall.T @ A                                               # primal weights [F, out]
    return (lambda Z: ((Z - mu) / sd) @ W + ym), a


class MLP(nn.Module):
    def __init__(self, kind, ncam, D, out, width=512, proj=32, dropout=0.1):
        super().__init__()
        self.kind = kind
        if kind == "grid":
            self.proj = nn.Linear(D, proj)
            fin = ncam * 65 * proj
        else:
            fin = ncam * D                  # D = 2 * 768 already (CLS ++ mean patch)
        self.net = nn.Sequential(nn.Linear(fin, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, out))

    def forward(self, x):
        if self.kind == "grid":
            x = self.proj(x)
        return self.net(x.flatten(1))


def mlp_fit(kind, Xtr, Ytr, Xs, Ys, steps=6000, seed=0):
    torch.manual_seed(seed)
    mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True).clamp_min(1e-4)
    m = MLP(kind, Xtr.shape[1], Xtr.shape[-1], Ytr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best = (1e9, None); g = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, len(Xtr), (256,), generator=g).to(DEV)
        loss = F.mse_loss(m((Xtr[idx] - mu) / sd), Ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 250 == 0:
            m.eval()
            with torch.no_grad():
                e = F.mse_loss(m((Xs - mu) / sd), Ys).item()
            m.train()
            if e < best[0]:
                best = (e, {k: v.clone() for k, v in m.state_dict().items()}, step + 1)
    m.load_state_dict(best[1]); m.eval()
    return (lambda Z: m((Z - mu) / sd)), best[2]


def metrics(P, Y, T):
    """P, Y raw units [N, 28] numpy. Per task: picked / goal rel error (cm)."""
    out = {}
    for tid in MOVE_TASKS:
        s = T == tid
        row = {}
        for role in ["picked", "goal"]:
            k = OBJ_NAMES.index(ROLES[tid][role])
            e = (P[s, 3 * k:3 * k + 3] - Y[s, 3 * k:3 * k + 3]) * 100
            row[role] = dict(obj=ROLES[tid][role], rmse_xyz_cm=np.sqrt((e ** 2).mean(0)).tolist(),
                             rmse_axis_cm=float(np.sqrt((e ** 2).mean())), median_xy_cm=float(np.median(np.linalg.norm(e[:, :2], axis=1))),
                             p90_xy_cm=float(np.percentile(np.linalg.norm(e[:, :2], axis=1), 90)))
        out[str(tid)] = row
    r2 = 1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    out["r2_rel_mean"] = float(r2[:21].mean()); out["r2_grip"] = float(r2[21]); out["r2_rot6d_mean"] = float(r2[22:].mean())
    out["all_rel_rmse_axis_cm"] = float(np.sqrt(((P[:, :21] - Y[:, :21]) ** 2).mean()) * 100)
    return out


def summary_row(m):
    pk = [m[str(t)]["picked"]["rmse_axis_cm"] for t in MOVE_TASKS]; gl = [m[str(t)]["goal"]["rmse_axis_cm"] for t in MOVE_TASKS]
    pxy = [m[str(t)]["picked"]["median_xy_cm"] for t in MOVE_TASKS]
    return np.mean(pk), np.mean(gl), np.mean(pxy)


def temporal(pred_fn, kind, cams, ysd, ym):
    """Apply decoder to Phase 0 demo sequences (demos 45-49) -> error decomposition of the picked rel (cm)."""
    res = {}
    for tid in MOVE_TASKS:
        st = np.load(os.path.join(STATE_DIR, f"task{tid}.npz"))
        k = OBJ_NAMES.index(ROLES[tid]["picked"])
        biases, within, ac1 = [], [], []
        for d in range(45, 50):
            f = np.load(os.path.join(P0_FEAT, f"{TASKS[tid]}_{d}.npz"))
            grid = np.stack([f["agentview_grid"], f["eye_in_hand_grid"]], 1); glob = np.stack([f["agentview_glob"], f["eye_in_hand_glob"]], 1)
            with torch.no_grad():
                P = pred_fn(feats(grid, glob, kind, cams)).cpu().numpy() * ysd + ym
            y = st["raw"][st["demo"] == d][:, 21 + 3 * k: 24 + 3 * k]
            assert len(y) == len(P), (len(y), len(P))
            e = (P[:, 3 * k:3 * k + 3] - y) * 100
            biases.append(e.mean(0)); within.append(e - e.mean(0))
            ac1.append(np.mean([np.corrcoef(e[:-1, a], e[1:, a])[0, 1] for a in range(3)]))
        B = np.array(biases); Wn = np.concatenate(within)
        res[str(tid)] = dict(bias_std_axis_cm=float(np.sqrt((B ** 2).mean())), within_std_axis_cm=float(np.sqrt((Wn ** 2).mean())),
                             lag1_autocorr=float(np.mean(ac1)))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    t0 = time.time()
    G, C, Y, T, Dm = load_b1()
    tr, se, te = (Dm <= 41), (Dm >= 42) & (Dm <= 44), Dm >= 45
    ym, ysd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    Yn = torch.as_tensor((Y - ym) / ysd).to(DEV)
    results, L = {}, []
    best = None
    for kind in ["z", "grid"]:
        for cam, cl in CAMS.items():
            X = feats(G, C, kind, cl)
            for head in ["linear", "mlp"]:
                if head == "linear":
                    Xf = X.flatten(1)
                    fn, hp = ridge_fit(Xf[tr], Yn[tr], Xf[se], Yn[se])
                    pred = lambda Z, fn=fn: fn(Z.flatten(1))
                else:
                    fn, hp = mlp_fit(kind, X[tr], Yn[tr], X[se], Yn[se])
                    pred = fn
                with torch.no_grad():
                    P = pred(X[te]).cpu().numpy() * ysd + ym
                m = metrics(P, Y[te], T[te]); m["hp"] = hp
                key = f"{kind}|{cam}|{head}"; results[key] = m
                pk, gl, pxy = summary_row(m)
                print(f"{key}: picked rmse/axis {pk:.2f} cm, goal {gl:.2f} cm, picked median xy {pxy:.2f} cm, R2 rel {m['r2_rel_mean']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                if best is None or pk < best[0]:
                    best = (pk, key, pred, kind, cl)
            del X; torch.cuda.empty_cache()
    results["temporal_best"] = dict(decoder=best[1], per_task=temporal(best[2], best[3], best[4], ysd, ym))
    results["n"] = dict(train=int(tr.sum()), select=int(se.sum()), test=int(te.sum()))
    save_json(results, os.path.join(REPORTS, "b2_decoders.json"))
    print("done", time.time() - t0)
