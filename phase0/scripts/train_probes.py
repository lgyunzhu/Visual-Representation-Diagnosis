"""Step 6 (+ sanity checks 4-8, probe side): attribute probes per group for one encoder.

  python scripts/train_probes.py --enc dinov2            # full: linear/MLP/ridge/mean + checks
  python scripts/train_probes.py --enc dinov2_rand --refs_only   # random-init reference (linear + ridge)

Train: probe-train demos 30-44 (all tasks pooled, no task input). Eval: probe-val demos 45-49.
Output: $P0/outputs/probes/<enc>/results.json, probe_<group>.pt (contains raw_W for projection)
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import torch
from src.common import TASKS, PROBE_TRAIN, PROBE_VAL, OUT, save_json, seed_all
from src.data import load_feats, load_gt
from src.gt import GROUPS
from src.probe import (AttnLinearProbe, AttnMLPProbe, train_probe, predict, r2_report, ridge_fit_predict)
from src.projection import TokenIntervention, rank_of

PROBE_HP = dict(steps=4000, bs=256, lr=1e-3, wd=1e-4, n_queries=4, seed=0)


def load_split(enc, demos):
    G, Gl, Y, M, T = [], [], {g: [] for g in GROUPS}, {g: [] for g in GROUPS}, []
    for tid, task in enumerate(TASKS):
        for d in demos:
            grid, glob = load_feats(enc, task, d, use_glob=True)
            gt, mk = load_gt(task, d)
            assert len(grid) == len(gt["gripper"]), (task, d)
            G.append(grid); Gl.append(glob.reshape(len(glob), -1)); T.append(np.full(len(grid), tid))
            for g in GROUPS:
                Y[g].append(gt[g]); M[g].append(np.broadcast_to(mk[g], gt[g].shape).astype(np.float32))
    return (np.concatenate(G), np.concatenate(Gl), {g: np.concatenate(Y[g]) for g in GROUPS},
            {g: np.concatenate(M[g]) for g in GROUPS}, np.concatenate(T))


def main(enc, refs_only=False, groups=GROUPS, device="cuda", proj_groups=("gripper",), inlp_rounds=8, stage="all"):
    """stage: 'all' | 'basic' (linear/ridge/mean/mlp/shuffled) | 'proj' (checks 7/8 using saved probe W).
    Per-group results go to results_<group>[_proj].json (merged by merge())."""
    seed_all(0)
    od = os.path.join(OUT, "probes", enc); os.makedirs(od, exist_ok=True)
    save_json(dict(enc=enc, probe_hp=PROBE_HP, train_demos=PROBE_TRAIN, val_demos=PROBE_VAL,
                   r2="per-dim R2 on normalised targets (valid dims), averaged; per-task excludes dims with within-task std<0.05"),
              os.path.join(od, "config.json"))
    t0 = time.time()
    Gtr, Gltr, Ytr, Mtr, Ttr = load_split(enc, PROBE_TRAIN)
    Gva, Glva, Yva, Mva, Tva = load_split(enc, PROBE_VAL)
    print(f"loaded train {Gtr.shape} val {Gva.shape} in {time.time() - t0:.0f}s", flush=True)
    Xtr = torch.as_tensor(Gtr, device=device); Xva = torch.as_tensor(Gva, device=device)
    D = Xtr.shape[-1]
    res = dict(enc=enc, n_train=int(len(Gtr)), n_val=int(len(Gva)), groups={})
    tt = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    hp = dict(steps=PROBE_HP["steps"], bs=PROBE_HP["bs"], lr=PROBE_HP["lr"], wd=PROBE_HP["wd"], seed=PROBE_HP["seed"], device=device)

    def fit_eval(model_cls, g, Y=None, intervention=None, seed=0):
        Ytrain = Ytr[g] if Y is None else Y
        m = model_cls(D, Ytr[g].shape[1], PROBE_HP["n_queries"])
        train_probe(m, Xtr, tt(Ytrain), tt(Mtr[g]), intervention=intervention, **{**hp, "seed": seed})
        p = predict(m, Xva, intervention=intervention).cpu().numpy()
        return m, r2_report(p, Yva[g], Mva[g], Tva)

    for g in groups:
        t1 = time.time(); R = {}
        if stage in ("all", "basic"):
            lin, R["linear"] = fit_eval(AttnLinearProbe, g)
            W = lin.raw_W().cpu()
            torch.save(dict(raw_W=W, state=lin.state_dict(), hp=PROBE_HP, group=g, enc=enc), os.path.join(od, f"probe_{g}.pt"))
            R["W_rank"] = rank_of(W)
            R["W_singular_values"] = torch.linalg.svdvals(W.double()).tolist()
            pr, lam = ridge_fit_predict(Gltr.astype(np.float32), Ytr[g], Mtr[g], Glva.astype(np.float32))
            R["glob_ridge"] = r2_report(pr, Yva[g], Mva[g], Tva); R["glob_ridge"]["lambda"] = lam
            mean_pred = np.broadcast_to((Ytr[g] * Mtr[g]).sum(0) / np.maximum(Mtr[g].sum(0), 1), Yva[g].shape)
            R["predict_mean"] = r2_report(mean_pred, Yva[g], Mva[g], Tva)
            if not refs_only:
                _, R["mlp"] = fit_eval(AttnMLPProbe, g)
                if g == "gripper":   # check 5: shuffled labels (frame-level permutation of train targets)
                    perm = np.random.default_rng(0).permutation(len(Ytr[g]))
                    _, R["shuffled_labels"] = fit_eval(AttnLinearProbe, g, Y=Ytr[g][perm])
        if stage in ("all", "proj") and not refs_only and g in proj_groups:   # checks 7/8 (probe side)
            ck = torch.load(os.path.join(od, f"probe_{g}.pt"), map_location="cpu")
            W = ck["raw_W"]
            lin = AttnLinearProbe(D, Ytr[g].shape[1], PROBE_HP["n_queries"]); lin.load_state_dict(ck["state"]); lin.to(device).eval()
            iv = TokenIntervention.from_probe(W)
            R["W_rank"] = iv.rank
            p = predict(lin, Xva).cpu().numpy(); R["linear_reloaded"] = r2_report(p, Yva[g], Mva[g], Tva)
            # original (frozen) probe evaluated on projected tokens: must collapse to its bias
            p = predict(lin, Xva, intervention=iv).cpu().numpy()
            R["original_probe_on_projected"] = r2_report(p, Yva[g], Mva[g], Tva)
            _, R["after_projection_refit"] = fit_eval(AttnLinearProbe, g, intervention=iv, seed=1)
            _, R["after_projection_refit_mlp"] = fit_eval(AttnMLPProbe, g, intervention=iv, seed=1)
            ivr = TokenIntervention.random(D, iv.rank, seed=0)
            _, R["after_random_projection_refit"] = fit_eval(AttnLinearProbe, g, intervention=ivr, seed=1)
            # diagnostic: iterative nullspace projection (INLP) until a re-fit linear probe fails
            Ws, inlp = [W], []
            for k in range(inlp_rounds):
                ivk = TokenIntervention.from_probe(torch.cat(Ws))
                mk, rk = fit_eval(AttnLinearProbe, g, intervention=ivk, seed=10 + k)
                inlp.append(dict(round=k + 1, total_rank=ivk.rank, pooled_r2=rk["pooled"]))
                print(f"  INLP round {k + 1} rank {ivk.rank} refit R2 {rk['pooled']:.3f}", flush=True)
                if rk["pooled"] < 0.1:
                    break
                Ws.append(mk.raw_W().cpu())
            R["inlp"] = inlp
            torch.save(dict(raw_W_stack=torch.cat(Ws), rounds=inlp), os.path.join(od, f"inlp_{g}.pt"))
        R["time_s"] = time.time() - t1
        save_json(R, os.path.join(od, f"results_{g}{'_proj' if stage == 'proj' else ''}.json"))
        print(f"[{enc}] {g} ({stage}): " + json.dumps({k: (v["pooled"] if isinstance(v, dict) and "pooled" in v else None)
                                                      for k, v in R.items() if isinstance(v, dict)}) + f" ({R['time_s']:.0f}s)", flush=True)
    merge(enc)


def merge(enc):
    od = os.path.join(OUT, "probes", enc)
    res = dict(enc=enc, groups={})
    for g in GROUPS:
        R = {}
        for sfx in ["", "_proj"]:
            p = os.path.join(od, f"results_{g}{sfx}.json")
            if os.path.exists(p):
                R.update(json.load(open(p)))
        if R:
            res["groups"][g] = R
    save_json(res, os.path.join(od, "results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True)
    ap.add_argument("--refs_only", action="store_true")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--stage", default="all", choices=["all", "basic", "proj"])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    main(a.enc, refs_only=a.refs_only, device=a.device, groups=a.groups.split(","), stage=a.stage)
