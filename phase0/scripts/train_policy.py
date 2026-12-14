"""Steps 5/7/10: train the visual policy or the oracle on cached features / GT, optionally evaluate.

  python scripts/train_policy.py --kind visual --enc dinov2 --seed 0 --run pilot_dinov2_s0 --eval
  python scripts/train_policy.py --kind oracle --seed 0 --run pilot_oracle_s0 --eval
  python scripts/train_policy.py --grid            # Step 5 hyper-parameter grid (DINOv2, seed 0)
"""
import os, sys, json, argparse, itertools
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import torch
from src.common import OUT, CONFIGS, save_json, load_json, LOGS
from src.train import train, DEFAULT_HP

FROZEN_HP = os.path.join(CONFIGS, "policy_hp_frozen.json")


def run_eval(run, args):
    from scripts.eval_policy import evaluate
    evaluate(run, base_seed=args.env_seed, n_envs=args.n_envs, videos=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="visual", choices=["visual", "oracle"])
    ap.add_argument("--enc", default="dinov2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_demos", type=int, default=10)
    ap.add_argument("--run", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--env_seed", type=int, default=0)
    ap.add_argument("--n_envs", type=int, default=20)
    ap.add_argument("--grid_one", default=None, help="'lr,steps': train one grid config")
    ap.add_argument("--grid_collect", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    GRID = [(lr, st) for lr in [1e-4, 3e-4, 1e-3] for st in [10000, 20000]]
    if a.grid_one:
        lr, st = float(a.grid_one.split(",")[0]), int(a.grid_one.split(",")[1])
        train("visual", enc="dinov2", seed=0, hp=dict(lr=lr, steps=st), run_name=f"hpgrid/dinov2_s0_lr{lr:g}_steps{st}", device=a.device)
        sys.exit(0)
    if a.grid_collect:
        res = []
        for lr, st in GRID:
            ti = load_json(os.path.join(OUT, f"hpgrid/dinov2_s0_lr{lr:g}_steps{st}", "train_info.json"))
            res.append(dict(lr=lr, steps=st, heldout_l1=ti["final_heldout_l1"], train_s=ti["train_time_s"], device=a.device))
        best = min(res, key=lambda r: r["heldout_l1"])
        hp = {**DEFAULT_HP, "lr": best["lr"], "steps": best["steps"]}
        save_json(dict(grid=res, best=best, frozen_hp=hp,
                       criterion="held-out action L1 (normalised actions) on probe-val demos 45-49, DINOv2, seed 0"),
                  os.path.join(OUT, "hpgrid", "grid_results.json"))
        save_json(hp, FROZEN_HP); print("FROZEN", hp, res)
        sys.exit(0)
    sys.path.insert(0, os.path.expandvars("$REPO/phase0/scripts"))
    if a.grid:
        res = []
        for lr, steps in itertools.product([1e-4, 3e-4, 1e-3], [10000, 20000]):
            run = f"hpgrid/dinov2_s0_lr{lr:g}_steps{steps}"
            _, _, info = train("visual", enc="dinov2", seed=0, hp=dict(lr=lr, steps=steps), run_name=run)
            res.append(dict(lr=lr, steps=steps, heldout_l1=info["final_heldout_l1"], train_s=info["train_time_s"]))
            print(res[-1], flush=True)
        best = min(res, key=lambda r: r["heldout_l1"])
        hp = {**DEFAULT_HP, "lr": best["lr"], "steps": best["steps"]}
        save_json(dict(grid=res, best=best, frozen_hp=hp,
                       criterion="held-out action L1 (normalised actions) on probe-val demos 45-49, DINOv2, seed 0"),
                  os.path.join(OUT, "hpgrid", "grid_results.json"))
        save_json(hp, FROZEN_HP)
        print("FROZEN", hp)
        sys.exit(0)
    hp = load_json(FROZEN_HP) if os.path.exists(FROZEN_HP) else dict(DEFAULT_HP)
    if a.lr: hp["lr"] = a.lr
    if a.steps: hp["steps"] = a.steps
    run = a.run or (f"{a.kind}_{a.enc}_s{a.seed}" if a.kind == "visual" else f"oracle_s{a.seed}")
    assert os.path.exists(FROZEN_HP) or a.lr, "run the HP grid first (frozen HP missing)"
    train(a.kind, enc=a.enc if a.kind == "visual" else None, seed=a.seed, hp=hp, n_demos=a.n_demos, run_name=run, device=a.device)
    if a.eval:
        from eval_policy import evaluate
        evaluate(run, base_seed=a.env_seed, n_envs=a.n_envs, videos=True)
