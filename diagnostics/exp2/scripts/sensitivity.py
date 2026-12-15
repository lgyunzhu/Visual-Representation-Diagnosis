"""Step 6: offline sensitivity of the policy to the picked / an unneeded object's relative position.

For every demo frame of the 7 MOVE_TASKS (all 50 demos), shift the object's `rel` input by 6 cm in a random
planar direction (5 directions per frame, all other inputs fixed) and measure the mean absolute change of the
FIRST predicted action (normalized [-1,1] space, mean over the 7 dims). Arms without object inputs (A3) are 0
by construction; in A2 the unneeded object's rel is masked, so its sensitivity is 0 by construction.
-> reports/sensitivity.md, reports/sensitivity.json
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
sys.path.insert(0, os.path.expandvars("$REPO/exp2/scripts"))
import numpy as np
import torch
from src.common import MOVE_TASKS, ROLES, OBJ_NAMES, unneeded_obj, REPORTS, save_json
from src.policy import arm_columns
from train import load_data, load_policy

N_DIR = 5
SHIFT = 0.06


@torch.no_grad()
def sens(model, cols, names, X, T, obj, rng):
    key = f"rel_{obj}"
    jj = [k for k, n in enumerate(names) if n == key]
    if not jj:
        return np.zeros(len(X))
    x = torch.as_tensor(X[:, cols]); t = torch.as_tensor(T).long()
    base = model(x, t)[:, 0]
    out = np.zeros(len(X))
    for _ in range(N_DIR):
        ang = rng.uniform(0, 2 * np.pi, len(X))
        d = np.stack([np.cos(ang), np.sin(ang)], 1) * SHIFT
        x2 = x.clone(); x2[:, jj[0]] += torch.as_tensor(d[:, 0], dtype=x.dtype); x2[:, jj[1]] += torch.as_tensor(d[:, 1], dtype=x.dtype)
        out += (model(x2, t)[:, 0] - base).abs().mean(1).numpy()
    return out / N_DIR


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,A1,A2,A3")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    torch.set_num_threads(4)
    data = load_data(list(range(50)), tasks=MOVE_TASKS)
    res = {}
    for arm in a.arms.split(","):
        cols, names = arm_columns(arm)
        for s in a.seeds.split(","):
            run = f"{arm}_all_s{s}"
            if not os.path.exists(os.path.join(os.environ.get("SCRATCH", ""), "phase0/activation/ckpt", run, "ckpt.pt")):
                continue
            m, info = load_policy(run)
            rng = np.random.default_rng(1234)
            for tid in MOVE_TASKS:
                sel = data["task"] == tid
                X, T = data["x"][sel], data["task"][sel]
                for role, obj in [("picked", ROLES[tid]["picked"]), ("unneeded", unneeded_obj(tid))]:
                    v = sens(m, cols, names, X, T, obj, rng)
                    res.setdefault(arm, {}).setdefault(str(tid), {}).setdefault(role, []).append(float(v.mean()))
    save_json(res, os.path.join(REPORTS, "sensitivity.json"))
    L = ["# Offline sensitivity (Step 6)", "",
         "Mean |change of the first predicted action| (normalized [-1,1] units, mean over 7 dims) when the object's `rel` input",
         f"is shifted by {SHIFT * 100:.0f} cm in a random planar direction ({N_DIR} directions per demo frame, all 50 demos per task).",
         "Mean over the 3 training seeds (min-max over seeds in brackets).", "",
         "| task (picked / unneeded) | " + " | ".join(f"{arm} picked | {arm} unneeded" for arm in res) + " |",
         "|---|" + "---|---|" * len(res)]
    for tid in MOVE_TASKS:
        row = [f"{tid + 1} ({ROLES[tid]['picked']} / {unneeded_obj(tid)})"]
        for arm in res:
            for role in ["picked", "unneeded"]:
                v = res[arm][str(tid)][role]
                row.append(f"{np.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}]")
        L.append("| " + " | ".join(row) + " |")
    row = ["mean over tasks"]
    for arm in res:
        for role in ["picked", "unneeded"]:
            row.append(f"{np.mean([np.mean(res[arm][str(t)][role]) for t in MOVE_TASKS]):.3f}")
    L.append("| " + " | ".join(row) + " |")
    open(os.path.join(REPORTS, "sensitivity.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
