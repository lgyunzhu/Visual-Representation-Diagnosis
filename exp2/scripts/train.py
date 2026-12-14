"""Step 3: train a state-input policy for one arm and seed.

  python scripts/train.py --arm A0 --seed 0 --lr 1e-3 --steps 20000 --split holdout   # grid / held-out L1
  python scripts/train.py --arm A1 --seed 1 --split all                               # final (frozen HPs)
  --train_noise_cm S  adds N(0, S cm) to every rel input during training (Stage B, M2)
"""
import os, sys, time, json, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
import torch
import torch.nn.functional as F
from src.common import STATE_DIR, CKPT_DIR, CONFIGS, seed_all, save_json, load_json
from src.policy import StatePolicy, arm_columns, rel_columns_in_arm, cosine_lr

FIXED = dict(batch=256, wd=1e-2, warmup=500, dropout=0.1, K=8, grad_clip=1.0, width=512, depth=3, task_dim=128,
             scale_floor_frac=0.1)


def action_chunks(actions, K):
    T = len(actions)
    idx = np.minimum(np.arange(T - 1)[:, None] + 1 + np.arange(K)[None], T - 1)
    return actions[idx]


def load_data(demos, K=8, tasks=range(10)):
    X, A, TK, D = [], [], [], []
    demos = set(demos)
    for tid in tasks:
        z = np.load(os.path.join(STATE_DIR, f"task{tid}.npz"))
        for d in sorted(set(z["demo"].tolist()) & demos):
            m = z["demo"] == d
            raw = z["raw"][m]
            ch = action_chunks(z[f"actions_d{d}"], K)
            assert len(raw) == len(ch), (tid, d, len(raw), len(ch))
            X.append(raw); A.append(ch); TK.append(np.full(len(raw), tid)); D.append(np.full(len(raw), d))
    return dict(x=np.concatenate(X), act=np.concatenate(A).astype(np.float32), task=np.concatenate(TK), demo=np.concatenate(D))


def train(arm, seed, lr, steps, split, run, train_noise_cm=0.0, threads=4, device="cpu", log=print):
    torch.set_num_threads(threads)
    seed_all(seed)
    hp = dict(FIXED, lr=lr, steps=steps)
    tr_demos = list(range(45)) if split == "holdout" else list(range(50))
    va_demos = list(range(45, 50))
    cols, names = arm_columns(arm)
    tr = load_data(tr_demos, hp["K"]); va = load_data(va_demos, hp["K"])
    Xtr = torch.as_tensor(tr["x"][:, cols]); Xva = torch.as_tensor(va["x"][:, cols])
    flat = tr["act"].reshape(-1, 7)
    lo, hi = flat.min(0), flat.max(0); mid, half = (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-6)
    norm = lambda a: np.clip((a - mid) / half, -1, 1).astype(np.float32)
    Atr = torch.as_tensor(norm(tr["act"])); Ava = torch.as_tensor(norm(va["act"]))
    Ttr = torch.as_tensor(tr["task"]).long(); Tva = torch.as_tensor(va["task"]).long()
    Xtr, Xva, Atr, Ava, Ttr, Tva = [t.to(device) for t in (Xtr, Xva, Atr, Ava, Ttr, Tva)]
    model = StatePolicy(arm, len(cols), K=hp["K"], width=hp["width"], depth=hp["depth"], task_dim=hp["task_dim"],
                        dropout=hp["dropout"])
    xn = tr["x"][:, cols].astype(np.float64)
    floor = model.set_stats(xn.mean(0), xn.std(0), hp["scale_floor_frac"])
    model.to(device)
    relc = torch.as_tensor(rel_columns_in_arm(arm)).to(device) if train_noise_cm > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=hp["wd"])
    gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def l1(X, T, A):
        model.eval(); tot = 0.0
        for i in range(0, len(X), 8192):
            tot += F.l1_loss(model(X[i:i + 8192], T[i:i + 8192]), A[i:i + 8192], reduction="sum").item()
        model.train(); return tot / A.numel()

    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, steps, hp["warmup"], lr)
        idx = torch.randint(0, len(Xtr), (hp["batch"],), generator=gen).to(device)
        x = Xtr[idx]
        if relc is not None:
            x = x.clone(); x[:, relc] += torch.randn(len(x), len(relc), generator=gen).to(device) * (train_noise_cm / 100.0)
        loss = F.l1_loss(model(x, Ttr[idx]), Atr[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"]); opt.step()
        if (step + 1) % 2000 == 0 or step == 0:
            v = l1(Xva, Tva, Ava)
            curve.append(dict(step=step + 1, train_loss=loss.item(), val_l1=v))
            log(f"[{run}] step {step + 1} train {loss.item():.4f} val_l1 {v:.4f} ({time.time() - t0:.0f}s)")
    info = dict(arm=arm, seed=seed, split=split, hp=hp, train_noise_cm=train_noise_cm, cols=cols.tolist(), input_names=names,
                scale_floor=floor, train_demos=tr_demos, val_demos=va_demos,
                val_note="val demos 45-49 are held out only when split=holdout; with split=all they are training data",
                n_train_frames=len(Xtr), final_train_l1=l1(Xtr[:20000], Ttr[:20000], Atr[:20000]),
                final_val_l1=l1(Xva, Tva, Ava), curve=curve, train_time_s=time.time() - t0,
                action_norm=dict(lo=lo.tolist(), hi=hi.tolist()))
    od = os.path.join(CKPT_DIR, run); os.makedirs(od, exist_ok=True)
    model.cpu()
    torch.save(dict(model=model.state_dict(), info=info), os.path.join(od, "ckpt.pt"))
    save_json(info, os.path.join(od, "train_info.json"))
    log(f"[{run}] done val_l1 {info['final_val_l1']:.4f} time {info['train_time_s']:.0f}s")
    return info


def load_policy(run, device="cpu"):
    ck = torch.load(os.path.join(CKPT_DIR, run, "ckpt.pt"), map_location=device, weights_only=False)
    info = ck["info"]; hp = info["hp"]
    m = StatePolicy(info["arm"], len(info["cols"]), K=hp["K"], width=hp["width"], depth=hp["depth"],
                    task_dim=hp["task_dim"], dropout=hp["dropout"])
    m.load_state_dict(ck["model"]); m.to(device).eval()
    return m, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--split", choices=["holdout", "all"], default="all")
    ap.add_argument("--train_noise_cm", type=float, default=0.0)
    ap.add_argument("--run", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.lr is None or a.steps is None:
        fz = load_json(os.path.join(CONFIGS, "hp_frozen.json"))
        a.lr = a.lr or fz["lr"]; a.steps = a.steps or fz["steps"]
    run = a.run or f"{a.arm}_{a.split}_s{a.seed}"
    train(a.arm, a.seed, a.lr, a.steps, a.split, run, a.train_noise_cm, a.threads, a.device)
