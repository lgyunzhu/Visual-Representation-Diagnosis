"""Step 7: statistics, figures, tables.

Success rate CI: cluster bootstrap over (task, start) clusters (each cluster = the 3 training seeds' episodes).
Arm differences: paired cluster bootstrap over the (task, start) clusters feasible for both arms (shared displacement).
Infeasible (task, start, condition) are excluded for every arm. 10,000 bootstrap resamples, seed 0.

  python scripts/analyze.py --files main,noise [--inits 0-29]
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
from src.common import EVAL_DIR, REPORTS, MOVE_TASKS, ROLES, save_json

B = 10000
DIST = {"std": 0, "nd3": 3, "nd6": 6, "nd10": 10}
NOISE_KIND = "iid"


def load(files):
    recs = []
    for f in files:
        p = os.path.join(EVAL_DIR, f"{f}.jsonl")
        if os.path.exists(p):
            recs += [json.loads(l) for l in open(p)]
    return recs


def arm_of(run):
    return run.rsplit("_all_s", 1)[0]


def clusters(recs, arm, cond, noise=0.0, tasks=None, inits=None):
    """-> {(task, init): [successes over seeds]} (feasible only)."""
    out = {}
    for r in recs:
        if arm_of(r["run"]) != arm or r["cond"] != cond or float(r.get("noise_cm", 0)) != noise:
            continue
        if noise and r.get("noise_kind", "iid") != NOISE_KIND:
            continue
        if r["success"] is None:
            continue
        if tasks is not None and r["task"] not in tasks:
            continue
        if inits is not None and r["init"] not in inits:
            continue
        out.setdefault((r["task"], r["init"]), []).append(float(r["success"]))
    return out


def boot_mean(cl, rng):
    keys = list(cl)
    if not keys:
        return dict(sr=float("nan"), lo=float("nan"), hi=float("nan"), n=0, n_clusters=0)
    tot = np.array([sum(cl[k]) for k in keys]); cnt = np.array([len(cl[k]) for k in keys])
    idx = rng.integers(0, len(keys), (B, len(keys)))
    bs = tot[idx].sum(1) / cnt[idx].sum(1)
    return dict(sr=float(tot.sum() / cnt.sum()) * 100, lo=float(np.percentile(bs, 2.5)) * 100,
                hi=float(np.percentile(bs, 97.5)) * 100, n=int(cnt.sum()), n_clusters=len(keys))


def boot_diff(c1, c2, rng):
    keys = sorted(set(c1) & set(c2))
    if not keys:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), n_clusters=0, p=float("nan"))
    d = np.array([np.mean(c1[k]) - np.mean(c2[k]) for k in keys])
    idx = rng.integers(0, len(keys), (B, len(keys)))
    bs = d[idx].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=float(d.mean()) * 100, lo=float(np.percentile(bs, 2.5)) * 100, hi=float(np.percentile(bs, 97.5)) * 100,
                n_clusters=len(keys), p_boot=float(max(p, 1.0 / B)))


def fmt(s):
    return f"{s['sr']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}] (n={s['n']})" if s["n"] else "-"


def fmtd(d):
    return f"{d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] (p={d['p_boot']:.4f}, {d['n_clusters']} clusters)" if d["n_clusters"] else "-"


def main(files, inits, tag, arms_order):
    rng = np.random.default_rng(0)
    recs = load(files)
    arms = [a for a in arms_order if any(arm_of(r["run"]) == a for r in recs)]
    conds = ["std", "nd3", "nd6", "nd10", "un6"]
    res = dict(sr={}, diff={}, per_task={}, noise={}, inits=sorted(inits) if inits else "all")
    L = [f"## Success rates ({tag})", "",
         "Success rate % [95% cluster-bootstrap CI] (n episodes). `std (all 10)`: all tasks; every other column: the 7 tasks",
         "whose picked object is movable (#2,3,5,6,7,9,10). Infeasible displacements are excluded for all arms.", "",
         "| arm | std (all 10) | std (7 tasks) | needed 3 cm | needed 6 cm | needed 10 cm | unneeded 6 cm |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        row = [arm]
        for cond, tasks in [("std", None), ("std", MOVE_TASKS)] + [(c, MOVE_TASKS) for c in conds[1:]]:
            s = boot_mean(clusters(recs, arm, cond, tasks=tasks, inits=inits), rng)
            key = cond + ("_all" if tasks is None and cond == "std" else "")
            res["sr"].setdefault(arm, {})[key] = s
            row.append(fmt(s))
        L.append("| " + " | ".join(row) + " |")
    # paired differences
    L += ["", f"## Paired differences, percentage points ({tag})", "",
          "Paired cluster bootstrap over shared (task, start) clusters; two-sided bootstrap p.", "",
          "| comparison | std (all 10) | needed 3 cm | needed 6 cm | needed 10 cm | unneeded 6 cm |", "|---|---|---|---|---|---|"]
    pairs = [(x, y) for x, y in [("A1", "A0"), ("A2", "A0"), ("A2", "A1"), ("A3", "A0"), ("A1b", "A0"), ("A1", "A3"),
                                 ("A2p", "A0"), ("A2g", "A0"), ("A2", "A2p"), ("A2", "A2g")] if x in arms and y in arms]
    for x, y in pairs:
        row = [f"{x} - {y}"]
        for cond, tasks in [("std", None)] + [(c, MOVE_TASKS) for c in conds[1:]]:
            d = boot_diff(clusters(recs, x, cond, tasks=tasks, inits=inits), clusters(recs, y, cond, tasks=tasks, inits=inits), rng)
            res["diff"].setdefault(f"{x}-{y}", {})[cond] = d
            row.append(fmtd(d))
        L.append("| " + " | ".join(row) + " |")
    # per-task
    L += ["", f"## Per-task success rate % ({tag})", "", "| task | " + " | ".join(f"{a} std | {a} nd6" for a in arms) + " |",
          "|---|" + "---|---|" * len(arms)]
    for t in range(10):
        row = [f"{t + 1}" + ("" if t in MOVE_TASKS else " (no move)")]
        for arm in arms:
            for cond in ["std", "nd6"]:
                c = clusters(recs, arm, cond, tasks=[t], inits=inits)
                v = [x for k in c.values() for x in k]
                res["per_task"].setdefault(arm, {}).setdefault(str(t), {})[cond] = (float(np.mean(v)) * 100, len(v)) if v else None
                row.append(f"{np.mean(v) * 100:.0f} ({len(v)})" if v else "-")
        L.append("| " + " | ".join(row) + " |")
    # noise
    noises = sorted(set(float(r.get("noise_cm", 0)) for r in recs if r.get("noise_cm", 0)))
    if noises:
        L += ["", f"## Test-time noise on every rel input ({tag})", "", "| arm | condition | sigma (cm) | SR % [CI] | diff vs A0 same condition (pp) |", "|---|---|---|---|---|"]
        for arm in arms:
            for cond in ["std", "nd3", "nd6", "nd10"]:
                for nz in [0.0] + noises:
                    c = clusters(recs, arm, cond, noise=nz, tasks=MOVE_TASKS, inits=inits)
                    if not c or (nz == 0.0 and not any(float(r.get("noise_cm", 0)) and arm_of(r["run"]) == arm and r["cond"] == cond for r in recs)):
                        continue
                    s = boot_mean(c, rng)
                    d = boot_diff(c, clusters(recs, "A0", cond, tasks=MOVE_TASKS, inits=inits), rng) if "A0" in arms else None
                    res["noise"].setdefault(arm, {}).setdefault(cond, {})[str(nz)] = dict(sr=s, diff_vs_A0=d)
                    L.append(f"| {arm} | {cond} | {nz:g} | {fmt(s)} | {fmtd(d) if d else '-'} |")
    return L, res, recs, arms


def figures(res, arms, out_prefix):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"A0": "#1f77b4", "A1": "#d62728", "A2": "#2ca02c", "A3": "#7f7f7f", "A1b": "#9467bd"}
    lab = {"A0": "A0 (all inputs, clock available)", "A1": "A1 (no joints / abs. ee)", "A2": "A2 (needed-object rel only)",
           "A3": "A3 (clock only, no objects)", "A1b": "A1b (A1 without ee_rot6d)"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, arm in enumerate(arms):
        xs, ys, lo, hi = [], [], [], []
        for c, d in DIST.items():
            s = res["sr"][arm].get(c)
            if s and s["n"]:
                xs.append(d + (i - len(arms) / 2) * 0.12); ys.append(s["sr"]); lo.append(s["sr"] - s["lo"]); hi.append(s["hi"] - s["sr"])
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col.get(arm), marker="o", capsize=3, label=lab.get(arm, arm))
        s = res["sr"][arm].get("un6")
        if s and s["n"]:
            ax.errorbar([6 + (i - len(arms) / 2) * 0.12 + 0.5], [s["sr"]], yerr=[[s["sr"] - s["lo"]], [s["hi"] - s["sr"]]],
                        color=col.get(arm), marker="o", mfc="white", capsize=3, ls="none")
    ax.set_xlabel("distance the needed (picked) object was moved (cm)"); ax.set_ylabel("success rate (%)")
    ax.set_xticks([0, 3, 6, 10]); ax.set_ylim(0, 100); ax.grid(alpha=0.3)
    ax.set_title("State-input policies, 7 tasks with a movable picked object\nhollow: unneeded object moved 6 cm", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(out_prefix + "_fig1_displacement.png", dpi=150); plt.close(fig)
    if res["noise"]:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for arm in res["noise"]:
            if "nd6" not in res["noise"][arm]:
                continue
            nz = sorted(res["noise"][arm]["nd6"], key=float)
            s0 = res["sr"][arm]["nd6"]
            xs = [0.0] + [float(n) for n in nz if float(n) > 0]
            ss = [s0] + [res["noise"][arm]["nd6"][n]["sr"] for n in nz if float(n) > 0]
            ax.errorbar(xs, [s["sr"] for s in ss], yerr=[[s["sr"] - s["lo"] for s in ss], [s["hi"] - s["sr"] for s in ss]],
                        marker="o", capsize=3, color=col.get(arm), label=f"{arm} + test-time noise on rel")
        for arm in ["A0", "A3"]:
            if arm in res["sr"]:
                s = res["sr"][arm]["nd6"]
                ax.axhline(s["sr"], color=col[arm], ls="--", label=f"{arm} (no noise)")
                ax.axhspan(s["lo"], s["hi"], color=col[arm], alpha=0.1)
        ax.set_xlabel("noise std sigma on every rel entry (cm)"); ax.set_ylabel("success rate (%), needed object moved 6 cm")
        ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out_prefix + "_fig2_noise.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="main,noise")
    ap.add_argument("--inits", default=None)
    ap.add_argument("--arms", default="A0,A1,A2,A3,A1b,A2p,A2g")
    ap.add_argument("--tag", default="starts 0-29")
    ap.add_argument("--out", default="results")
    ap.add_argument("--noise_kind", default="iid")
    a = ap.parse_args()
    NOISE_KIND = a.noise_kind
    inits = None
    if a.inits:
        x, y = a.inits.split("-"); inits = set(range(int(x), int(y) + 1))
    L, res, recs, arms = main(a.files.split(","), inits, a.tag, a.arms.split(","))
    save_json(res, os.path.join(REPORTS, f"{a.out}.json"))
    open(os.path.join(REPORTS, f"{a.out}.md"), "w").write("\n".join(L) + "\n")
    figures(res, arms, os.path.join(REPORTS, a.out))
    print("\n".join(L))
