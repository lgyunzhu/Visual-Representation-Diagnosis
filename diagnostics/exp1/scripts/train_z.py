"""Train one z-MLP policy for all 10 tasks.

--data: comma list of cond[:copies], e.g. "orig,aug10:0+1"  (copies joined by '+', default 0).
        A cond may be repeated to duplicate it (e.g. "orig,rr,rr" = original + 2 identical re-renders).
--noise SPEC: E1 feature-noise control. "cond=path_to_std.npy": Gaussian noise with that per-dim std
        (in standardised units) is added on the fly to every sample that came from `cond`.
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import torch
import torch.nn.functional as F
from src.zpolicy import ZPolicy, load_set, demos_for_seed, cosine_lr, OUTD

HP = dict(lr=1e-3, wd=1e-2, batch=256, steps=20000, warmup=500, K=8, width=512, depth=3, dropout=0.1, grad_clip=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enc", default="dinov2")
    ap.add_argument("--noise", default=None)
    ap.add_argument("--steps", type=int, default=HP["steps"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    hp = {**HP, "steps": a.steps}
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    demos = demos_for_seed(a.seed)
    tasks = list(range(10))
    parts, src = [], []
    for k, item in enumerate(a.data.split(",")):
        cond, _, cps = item.partition(":")
        copies = [int(c) for c in cps.split("+")] if cps else [0]
        s = load_set(cond, tasks, demos, copies, enc=a.enc, K=hp["K"])
        parts.append(s); src.append(np.full(len(s["z"]), k))
        print(f"  data {item}: {len(s['z'])} frames", flush=True)
    Z = torch.as_tensor(np.concatenate([p["z"] for p in parts]))
    T = torch.as_tensor(np.concatenate([p["task"] for p in parts])).long()
    A = np.concatenate([p["act"] for p in parts])
    S = torch.as_tensor(np.concatenate(src))
    # normalisation stats from the ORIGINAL demo features of this seed (identical for every condition)
    orig = load_set("orig", tasks, demos, [0], enc=a.enc, K=hp["K"])
    zo = orig["z"].astype(np.float32)
    mu, sd = zo.mean(0), zo.std(0)
    sd = np.maximum(sd, 0.1 * np.median(sd))
    flat = orig["act"].reshape(-1, 7)
    lo, hi = flat.min(0), flat.max(0)
    mid, half = (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-6)
    An = torch.as_tensor(np.clip((A - mid) / half, -1, 1))
    model = ZPolicy(Z.shape[1], K=hp["K"], width=hp["width"], depth=hp["depth"], dropout=hp["dropout"])
    model.z_mean.copy_(torch.as_tensor(mu)); model.z_std.copy_(torch.as_tensor(sd))
    noise_src, noise_std = None, None
    if a.noise:
        nc, path = a.noise.split("=")
        idx = [k for k, item in enumerate(a.data.split(",")) if item.partition(":")[0] == nc]
        noise_src = torch.as_tensor(idx)
        noise_std = torch.as_tensor(np.load(path) / sd).float()      # raw-unit std -> standardised units
    # held-out monitor: original images of demos 45-49
    va = load_set("orig", tasks, list(range(45, 50)), [0], enc=a.enc, K=hp["K"])
    Zv, Tv = torch.as_tensor(va["z"]), torch.as_tensor(va["task"]).long()
    Av = torch.as_tensor(np.clip((va["act"] - mid) / half, -1, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time(); curve = []
    model.train()
    for step in range(hp["steps"]):
        for gr in opt.param_groups:
            gr["lr"] = cosine_lr(step, hp["steps"], hp["warmup"], hp["lr"])
        idx = torch.randint(0, len(Z), (hp["batch"],), generator=g)
        zs = model.standardize(Z[idx])
        if noise_std is not None:
            m = torch.isin(S[idx], noise_src).float()[:, None]
            zs = zs + m * torch.randn(zs.shape, generator=g) * noise_std
        loss = F.l1_loss(model.forward_std(zs, T[idx]), An[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"]); opt.step()
        if (step + 1) % 5000 == 0:
            model.eval()
            with torch.no_grad():
                hv = F.l1_loss(model(Zv, Tv), Av).item()
            model.train()
            curve.append(dict(step=step + 1, train=loss.item(), heldout=hv))
            print(f"[{a.run}] step {step + 1} train {loss.item():.4f} heldout {hv:.4f} ({time.time() - t0:.0f}s)", flush=True)
    od = os.path.join(OUTD, "policies", a.run); os.makedirs(od, exist_ok=True)
    cfg = dict(vars(a), **hp, n_frames=int(len(Z)), demos=demos, curve=curve, train_s=time.time() - t0)
    torch.save(dict(model=model.state_dict(), cfg=cfg, action_norm=dict(lo=lo.tolist(), hi=hi.tolist())),
               os.path.join(od, "ckpt.pt"))
    json.dump(cfg, open(os.path.join(od, "cfg.json"), "w"), indent=1)
    print("saved", od, flush=True)


if __name__ == "__main__":
    main()
