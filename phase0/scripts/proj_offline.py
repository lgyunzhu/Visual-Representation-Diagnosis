"""Cached-feature path of the projection (checks 7/8, policy side, offline): held-out action L1 of a
trained visual policy on probe-val demos with (a) no intervention, (b) the probe-direction projection,
(c) random projections of the same rank (5 seeds), (d) the INLP subspace if available.
  python scripts/proj_offline.py --run pilot/visual_dinov2_s0 --probe_run probes/dinov2 --group gripper
"""
import os, sys, argparse
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import torch
import torch.nn.functional as F
from src.common import OUT, PROBE_VAL, save_json
from src.train import load_policy
from src.data import build_split
from src.projection import TokenIntervention

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--probe_run", required=True); ap.add_argument("--group", default="gripper")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
model, an, info = load_policy(a.run, a.device)
va = build_split(PROBE_VAL, info["hp"]["K"], enc=info["enc"], kind="visual")
X = torch.as_tensor(va["x"], device=a.device); T = torch.as_tensor(va["task"], device=a.device)
A = torch.as_tensor(an.norm(va["act"]), device=a.device)


@torch.no_grad()
def l1(iv=None):
    tot = 0.0
    for i in range(0, len(X), 512):
        x = X[i:i + 512].float()
        if iv is not None:
            x = iv(x)
        tot += F.l1_loss(model(x, T[i:i + 512]).float(), A[i:i + 512], reduction="sum").item()
    return tot / A.numel()


W = torch.load(os.path.join(OUT, a.probe_run, f"probe_{a.group}.pt"), map_location="cpu")["raw_W"]
ivp = TokenIntervention.from_probe(W)
res = dict(run=a.run, group=a.group, rank=ivp.rank, none=l1(), probe=l1(ivp),
           random=[l1(TokenIntervention.random(W.shape[1], ivp.rank, s)) for s in range(5)])
p = os.path.join(OUT, a.probe_run, f"inlp_{a.group}.pt")
if os.path.exists(p):
    Ws = torch.load(p, map_location="cpu")["raw_W_stack"]
    ivi = TokenIntervention.from_probe(Ws)
    res.update(inlp_rank=ivi.rank, inlp=l1(ivi), inlp_random=[l1(TokenIntervention.random(W.shape[1], ivi.rank, s)) for s in range(3)])
save_json(res, os.path.join(OUT, a.run, f"proj_offline_{a.group}.json"))
print(res)
