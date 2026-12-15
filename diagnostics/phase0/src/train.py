"""Training loop shared by the visual policy and the oracle (cached features / GT only)."""
import os, time, json, math
import numpy as np
import torch
import torch.nn.functional as F

from .common import TASKS, policy_demos, PROBE_VAL, save_json, seed_all, OUT
from .data import build_split, ActionNorm
from .policy import VisualPolicy
from .oracle import OraclePolicy

DEFAULT_HP = dict(lr=3e-4, batch=64, wd=1e-2, steps=20000, dropout=0.1, K=8, exec_steps=4, warmup=500,
                  loss="l1", grad_clip=1.0)


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * p))


def train(kind, enc=None, seed=0, hp=None, n_demos=10, run_name=None, device="cuda", log=print,
          eval_every=2000, intervention=None, mask_groups=()):
    hp = {**DEFAULT_HP, **(hp or {})}
    seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    demos = policy_demos(seed, n_demos)
    t0 = time.time()
    tr = build_split(demos, hp["K"], enc=enc, kind=kind)
    va = build_split(PROBE_VAL, hp["K"], enc=enc, kind=kind)
    flat = tr["act"].reshape(-1, 7)
    anorm = ActionNorm(flat.min(0), flat.max(0))
    Xtr = torch.as_tensor(tr["x"], device=device); Xva = torch.as_tensor(va["x"], device=device)
    Atr = torch.as_tensor(anorm.norm(tr["act"]), device=device); Ava = torch.as_tensor(anorm.norm(va["act"]), device=device)
    Ttr = torch.as_tensor(tr["task"], device=device); Tva = torch.as_tensor(va["task"], device=device)
    t_load = time.time() - t0
    if kind == "visual":
        model = VisualPolicy(Xtr.shape[-1], K=hp["K"], dropout=hp["dropout"]).to(device)
        g = torch.Generator().manual_seed(seed)
        sub = Xtr[torch.randperm(len(Xtr), generator=g)[:4000].to(device)].float().flatten(0, 2)
        model.set_token_stats(sub.mean(0), sub.std(0)); del sub
    else:
        model = OraclePolicy(K=hp["K"], dropout=hp["dropout"], mask_groups=mask_groups).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    gen = torch.Generator().manual_seed(seed)
    lossf = F.l1_loss if hp["loss"] == "l1" else F.mse_loss
    curve = []
    if device == "cuda": torch.cuda.reset_peak_memory_stats(device)
    t1 = time.time()

    @torch.no_grad()
    def heldout():
        model.eval(); tot, n = 0.0, 0
        for i in range(0, len(Xva), 1024):
            x = Xva[i:i + 1024]
            if intervention is not None:
                x = intervention(x)
            p = model(x, Tva[i:i + 1024])
            tot += F.l1_loss(p.float(), Ava[i:i + 1024], reduction="sum").item(); n += p.numel()
        model.train(); return tot / n

    model.train()
    for step in range(hp["steps"]):
        for gr in opt.param_groups:
            gr["lr"] = cosine_lr(step, hp["steps"], hp["warmup"], hp["lr"])
        idx = torch.randint(0, len(Xtr), (hp["batch"],), generator=gen).to(device)
        x = Xtr[idx]
        if intervention is not None:
            x = intervention(x)
        loss = lossf(model(x, Ttr[idx]).float(), Atr[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"]); opt.step()
        if (step + 1) % eval_every == 0 or step == 0:
            h = heldout(); curve.append(dict(step=step + 1, train_loss=loss.item(), heldout_l1=h))
            log(f"[{run_name}] step {step + 1} train {loss.item():.4f} heldout_l1 {h:.4f}")
    train_s = time.time() - t1
    final = heldout()
    info = dict(kind=kind, enc=enc, seed=seed, hp=hp, n_demos=n_demos, demos=demos, heldout_demos=PROBE_VAL,
                n_train_frames=int(len(Xtr)), n_val_frames=int(len(Xva)), n_params=n_params,
                final_heldout_l1=final, curve=curve, train_time_s=train_s, data_load_s=t_load,
                peak_gpu_mem_gb=torch.cuda.max_memory_allocated(device) / 1e9 if device == "cuda" else None, action_norm=anorm.state(),
                mask_groups=list(mask_groups))
    if run_name:
        od = os.path.join(OUT, run_name); os.makedirs(od, exist_ok=True)
        torch.save(dict(model=model.state_dict(), info=info), os.path.join(od, "ckpt.pt"))
        save_json(info, os.path.join(od, "train_info.json"))
    return model, anorm, info


def load_policy(run_name, device="cuda"):
    ck = torch.load(os.path.join(OUT, run_name, "ckpt.pt"), map_location=device)
    info = ck["info"]
    if info["kind"] == "visual":
        sd = ck["model"]; D = sd["tok_mean"].shape[0]
        model = VisualPolicy(D, K=info["hp"]["K"], dropout=info["hp"]["dropout"])
    else:
        model = OraclePolicy(K=info["hp"]["K"], dropout=info["hp"]["dropout"], mask_groups=info.get("mask_groups", ()))
    model.load_state_dict(ck["model"]); model.to(device).eval()
    an = ActionNorm(info["action_norm"]["lo"], info["action_norm"]["hi"])
    return model, an, info
