"""Step 8: closed-loop evaluation of a trained policy (visual or oracle).

  python scripts/eval_policy.py --run pilot_dinov2_s0 [--env_seed 0] [--tag base]
  python scripts/eval_policy.py --run pilot_dinov2_s0 --intervene probe --probe_run probes/dinov2 --group gripper
  python scripts/eval_policy.py --run pilot_dinov2_s0 --intervene random --probe_run probes/dinov2 --group gripper --rand_seed 0
Output: $P0/outputs/<run>/eval_<tag>.json (+ failure videos in videos_<tag>/)
"""
import os, sys, argparse, json
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import torch
from src.common import OUT, save_json, GT_DIR, load_json
from src.train import load_policy
from src.rollout import run_eval, make_visual_policy_fn, make_oracle_policy_fn
from src.encoders import build_encoder
from src.gt import GROUPS


def get_intervention(kind, probe_run, group, rand_seed=0):
    from src.projection import TokenIntervention
    W = torch.load(os.path.join(OUT, probe_run, f"probe_{group}.pt"), map_location="cpu")["raw_W"]
    if kind == "probe":
        return TokenIntervention.from_probe(W, desc=f"probe:{probe_run}:{group}")
    r = TokenIntervention.from_probe(W).rank
    return TokenIntervention.random(W.shape[1], r, rand_seed)


def evaluate(run, base_seed=0, n_envs=20, videos=True, tag=None, intervention=None, device="cuda", tasks=None, n_init=10):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model, anorm, info = load_policy(run, device)
    tag = tag or f"envseed{base_seed}"
    vd = os.path.join(OUT, run, f"videos_{tag}") if videos else None
    if device == "cuda": torch.cuda.reset_peak_memory_stats()
    if info["kind"] == "visual":
        enc = build_encoder(info["enc"], device=device)
        fn = make_visual_policy_fn(model, enc, anorm, device, intervention=intervention)
        res = run_eval(fn, n_envs=n_envs, base_seed=base_seed, video_dir=vd, tasks=tasks, n_init=n_init)
    else:
        st = load_json(os.path.join(GT_DIR, "norm_stats.json"))["stats"]
        gts = {g: (np.array(st[g]["mean"]), np.array(st[g]["std"])) for g in GROUPS}
        fn = make_oracle_policy_fn(model, anorm, device)
        res = run_eval(fn, n_envs=n_envs, base_seed=base_seed, video_dir=vd, want_gt=True, gt_stats=gts, tasks=tasks, n_init=n_init)
    res.update(run=run, tag=tag, intervention=getattr(intervention, "desc", None),
               intervention_rank=getattr(intervention, "rank", None),
               peak_gpu_mem_gb_eval=torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None, device=device)
    save_json(res, os.path.join(OUT, run, f"eval_{tag}.json"))
    print(json.dumps({k: res[k] for k in ["mean_success", "total_wall_s", "mean_episode_wall_s"]}),
          {t: round(v["success_rate"], 2) for t, v in res["per_task"].items()}, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--env_seed", type=int, default=0)
    ap.add_argument("--n_envs", type=int, default=20)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--intervene", choices=["none", "probe", "random"], default="none")
    ap.add_argument("--probe_run", default=None)
    ap.add_argument("--group", default="gripper")
    ap.add_argument("--rand_seed", type=int, default=0)
    ap.add_argument("--no_videos", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tasks", default=None, help="comma list (default all 10)")
    ap.add_argument("--n_init", type=int, default=10)
    a = ap.parse_args()
    iv = None if a.intervene == "none" else get_intervention(a.intervene, a.probe_run, a.group, a.rand_seed)
    tag = a.tag or (f"envseed{a.env_seed}" if iv is None else f"{a.intervene}_{a.group}_envseed{a.env_seed}")
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    evaluate(a.run, base_seed=a.env_seed, n_envs=a.n_envs, videos=not a.no_videos, tag=tag, intervention=iv, device=a.device,
             tasks=[int(t) for t in a.tasks.split(",")] if a.tasks else None, n_init=a.n_init)
