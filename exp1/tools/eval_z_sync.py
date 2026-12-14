"""Evaluate z-policies. Usage:
  python scripts/eval_z.py --out NAME --runs r1,r2,... --conds std,un6,nd6 [--inits 0-19] [--erase bowl,rand1,...]
Conditions: std | un<d> | nd<d> | un<d>@obj+obj (restrict which objects may be moved).
Specs = runs x seeds? (a run name is one trained policy; pass all seeds' runs) x conds x tasks x inits x erasers.
"""
import os, sys, argparse, time
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import torch
from src.rollout_z_sync import Evaluator
from src.scene import NEEDED
from src.zpolicy import OUTD


def parse_cond(c):
    if c == "std":
        return None
    objset = ""
    if "@" in c:
        c, objset = c.split("@")
    return (c[:2], float(c[2:]), objset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--conds", default="std")
    ap.add_argument("--inits", default="0-19")
    ap.add_argument("--erase", default="")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--wpt", type=int, default=2)
    ap.add_argument("--enc", default="dinov2")
    a = ap.parse_args()
    rr = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
    runs = a.runs.split(","); inits = rr(a.inits); tasks = rr(a.tasks)
    erasers = a.erase.split(",") if a.erase else [None]
    specs = []
    for c in a.conds.split(","):
        mv = parse_cond(c)
        for t in tasks:
            if mv and mv[0] == "nd" and not NEEDED[t]:
                continue
            for i in inits:
                for run in runs:
                    for e in erasers:
                        specs.append(dict(run=run, task=t, init=i, move=mv, erase=e))
    ev = Evaluator(workers_per_task=a.wpt, enc_name=a.enc, tasks=tasks)
    for run in runs:
        ev.add_policy(run)
    for e in erasers:
        if e:
            d = torch.load(os.path.join(OUTD, "erasers", a.enc, f"{e}.pt"))
            mu, M = d["mu"].cuda(), d["M"].cuda()
            ev.add_eraser(e, (lambda mu, M: (lambda z: z - (z - mu) @ M.T))(mu, M))
    od = os.path.join(OUTD, "evals"); os.makedirs(od, exist_ok=True)
    ev.run(specs, os.path.join(od, f"{a.out}.jsonl"), log=lambda m: print(m, flush=True))
    ev.close()


if __name__ == "__main__":
    main()
