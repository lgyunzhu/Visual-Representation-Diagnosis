"""Fit LEACE erasers (Belrose et al. 2023, closed form) on the probe10 set and check them with probes.

Data: demos 30-44 (fit) / 45-49 (test) of all tasks, 2 copies each, all 4 movable objects shifted by
U(0,10cm) before the demo touches them -> object positions vary independently of the robot.
Attributes: position (x,y,z) of bowl / cheese / bottle / plate, gripper position (positive control).
Random controls: the same whitened-space projection onto a random rank-3 subspace (seeds 1, 2).
Eraser: r(x) = x - W^+ P W (x - mu),  W = Sigma_xx^{-1/2},  P = proj onto range(W Sigma_xz).
Saved as (mu, M) with r(x) = x - (x - mu) M^T.
Also reports ridge-probe R^2 (fit on 30-44, test on 45-49) before and after erasure.
"""
import os, sys, json
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import torch
from src.zpolicy import load_set, OUTD

ATTR = {"bowl": slice(0, 3), "cheese": slice(3, 6), "bottle": slice(6, 9), "plate": slice(9, 12), "gripper": slice(12, 15)}


def leace(X, Zt, eig_floor=1e-6):
    mu = X.mean(0)
    Xc = X - mu
    Zc = Zt - Zt.mean(0)
    n = len(X)
    Sxx = Xc.T @ Xc / n
    Sxz = Xc.T @ Zc / n
    ev, U = torch.linalg.eigh(Sxx)
    keep = ev > eig_floor * ev.max()
    ev, U = ev[keep], U[:, keep]
    W = U @ torch.diag(ev.rsqrt()) @ U.T
    Wp = U @ torch.diag(ev.sqrt()) @ U.T
    return mu, W, Wp, Sxz


def proj(A):
    Q, R = torch.linalg.qr(A)
    r = (torch.abs(torch.diag(R)) > 1e-8 * torch.abs(torch.diag(R)).max()).sum()
    Q = Q[:, :r]
    return Q @ Q.T


def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1e1):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    ym = Ytr.mean(0)
    w = torch.linalg.solve(A.T @ A + lam * len(A) * 1e-3 * torch.eye(A.shape[1], dtype=A.dtype), A.T @ (Ytr - ym))
    P = B @ w + ym
    ss = ((Yte - P) ** 2).sum(0); st = ((Yte - Yte.mean(0)) ** 2).sum(0)
    r2 = 1 - ss / st
    return r2.mean().item(), (torch.sqrt(((Yte - P) ** 2).sum(1)).mean().item() * 100)


def main(enc="dinov2"):
    torch.set_num_threads(16)
    tr = load_set("probe10", range(10), range(30, 45), [0, 1], enc=enc, with_gt=True)
    te = load_set("probe10", range(10), range(45, 50), [0, 1], enc=enc, with_gt=True)
    X = torch.as_tensor(tr["z"].astype(np.float64)); Xt = torch.as_tensor(te["z"].astype(np.float64))
    G = torch.as_tensor(tr["gt"].astype(np.float64)); Gt = torch.as_tensor(te["gt"].astype(np.float64))
    print("fit frames", len(X), "test frames", len(Xt), flush=True)
    od = os.path.join(OUTD, "erasers", enc); os.makedirs(od, exist_ok=True)
    report = {}
    mu, W, Wp, _ = leace(X, G[:, :3])
    for name in list(ATTR) + ["rand1", "rand2"]:
        if name.startswith("rand"):
            g = torch.Generator().manual_seed(int(name[4:]))
            Rw = torch.randn(X.shape[1], 3, generator=g, dtype=torch.float64)
            P = proj(Rw)
        else:
            _, _, _, Sxz = leace(X, G[:, ATTR[name]])
            P = proj(W @ Sxz)
        M = Wp @ P @ W
        er = lambda x: x - (x - mu) @ M.T
        Xe, Xte = er(X), er(Xt)
        row = {}
        for a, sl in ATTR.items():
            r2b, eb = ridge_r2(X, G[:, sl], Xt, Gt[:, sl])
            r2a, ea = ridge_r2(Xe, G[:, sl], Xte, Gt[:, sl])
            row[a] = dict(r2_before=r2b, r2_after=r2a, err_cm_before=eb, err_cm_after=ea)
        row["rel_change_norm"] = ((Xt - Xte).norm(dim=1) / (Xt - mu).norm(dim=1)).mean().item()
        report[name] = row
        torch.save(dict(mu=mu.float(), M=M.float()), os.path.join(od, f"{name}.pt"))
        print(name, json.dumps({k: (round(v["r2_before"], 3), round(v["r2_after"], 3)) if isinstance(v, dict) else round(v, 4) for k, v in row.items()}), flush=True)
    json.dump(report, open(os.path.join(od, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:]))
