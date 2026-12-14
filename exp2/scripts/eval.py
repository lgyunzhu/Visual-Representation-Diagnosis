"""Step 5: closed-loop evaluation.

  python scripts/eval.py --arms A0,A1,A3 --seeds 0,1,2 --conds std,nd3,nd6,nd10,un6 --inits 0-29 --out main --workers 7
  python scripts/eval.py --arms A1 --conds nd6 --noise 1,2,4 --out noise
Tasks: std -> all 10 tasks; moved conditions -> the 7 MOVE_TASKS. Results: $ROOT/eval/<out>.jsonl (resumable).
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
sys.path.insert(0, os.path.expandvars("$REPO/exp2/scripts"))
import numpy as np
from src.common import MOVE_TASKS, EVAL_DIR, CONFIGS, load_json, save_json
import importlib
from train import load_policy


def rng_list(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--runs", default=None, help="explicit run names (overrides arms/seeds)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--conds", default="std,nd3,nd6,nd10,un6")
    ap.add_argument("--inits", default="0-29")
    ap.add_argument("--noise", default="0")
    ap.add_argument("--noise_kind", default="iid", choices=["iid", "bias"])
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", action="store_true", help="use src/rollout_trace.py (approach-distance diagnostic)")
    a = ap.parse_args()
    runs = a.runs.split(",") if a.runs else [f"{arm}_all_s{s}" for arm in a.arms.split(",") for s in rng_list(a.seeds)]
    conds = a.conds.split(","); inits = rng_list(a.inits); noises = [float(x) for x in a.noise.split(",")]
    plans = load_json(os.path.join(CONFIGS, "displacement_plans.json"))
    specs = []
    # order: condition first (in the given priority order), then noise, then run -> important cells finish first
    for cond in conds:
        for run in runs:
            tasks = list(range(10)) if cond == "std" else MOVE_TASKS
            if a.tasks:
                tasks = [t for t in tasks if t in rng_list(a.tasks)]
            for nz in noises:
                for t in tasks:
                    for i in inits:
                        specs.append(dict(run=run, task=t, init=i, cond=cond, noise_cm=nz,
                                          **({"noise_kind": a.noise_kind} if a.noise_kind != "iid" and nz else {})))
    tasks_used = sorted(set(s["task"] for s in specs))
    # spread workers over tasks proportionally to their number of episodes
    cnt = {t: sum(s["task"] == t for s in specs) for t in tasks_used}
    tot = sum(cnt.values())
    wpt = {t: max(1, round(a.workers * cnt[t] / tot)) for t in tasks_used}
    os.makedirs(EVAL_DIR, exist_ok=True)
    cfg = dict(vars(a), runs=runs, n_specs=len(specs), workers_per_task=wpt, max_steps=300, exec_steps=4)
    save_json(cfg, os.path.join(EVAL_DIR, f"{a.out}_config_{int(time.time())}.json"))
    Evaluator = importlib.import_module("src.rollout_trace" if a.trace else "src.rollout").Evaluator
    ev = Evaluator(wpt, plans, tasks=tasks_used, threads=a.threads)
    for run in runs:
        m, info = load_policy(run)
        ev.add_policy(run, m, info)
    res = ev.run(specs, os.path.join(EVAL_DIR, f"{a.out}.jsonl"))
    ev.close()
    print(json.dumps(res))
