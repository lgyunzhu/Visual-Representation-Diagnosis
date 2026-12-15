"""Aggregate EXP1 evaluations -> reports/results.md (+ results.json, figures).

Policy type = run name without the trailing _s<seed>. Episodes with an infeasible displacement are
dropped (never happens for std). Paired differences: episodes of two types are paired by
(seed, task, init, condition) - same scene by construction - and resampled with a bootstrap.
"""
import os, sys, json, glob, itertools
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
from collections import defaultdict
from src.zpolicy import OUTD
from src.scene import NEEDED, ALL_OBJ

EV = os.path.join(OUTD, "evals")
REP = os.path.expandvars("$REPO/exp1/reports")


def load(names=None):
    rows = []
    for f in sorted(glob.glob(os.path.join(EV, "*.jsonl"))):
        b = os.path.basename(f)[:-6]
        if (names and b not in names) or b.startswith("valid_") or b.startswith("prof_"):
            continue
        for line in open(f):
            r = json.loads(line)
            if r["success"] is None:
                continue
            r["type"], r["seed"] = r["run"].rsplit("_s", 1)
            m = r["move"]
            r["cond"] = "std" if not m else f"{m[0]}{m[1]:g}" + (f"@{m[2]}" if m[2] else "")
            r["erase"] = r.get("erase") or "none"
            rows.append(r)
    # de-duplicate by key (the same spec may appear in two eval files)
    seen, out = set(), []
    for r in rows:
        if r["key"] not in seen:
            seen.add(r["key"]); out.append(r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sr_table(rows, types, conds, erase="none"):
    out = {}
    for t in types:
        for c in conds:
            s = [r["success"] for r in rows if r["type"] == t and r["cond"] == c and r["erase"] == erase]
            if s:
                k, n = sum(s), len(s); lo, hi = wilson(k, n)
                out[(t, c)] = dict(sr=100 * k / n, lo=100 * lo, hi=100 * hi, n=n)
    return out


def paired(rows, ta, tb, cond, erase="none", B=5000, seed=0, tasks=None):
    """mean(success_a - success_b) over paired episodes, with a bootstrap 95% CI and two-sided p."""
    def key(r):
        return (r["seed"], r["task"], r["init"])
    A = {key(r): r["success"] for r in rows if r["type"] == ta and r["cond"] == cond and r["erase"] == erase and (tasks is None or r["task"] in tasks)}
    Bm = {key(r): r["success"] for r in rows if r["type"] == tb and r["cond"] == cond and r["erase"] == erase and (tasks is None or r["task"] in tasks)}
    ks = sorted(set(A) & set(Bm))
    if not ks:
        return None
    d = np.array([A[k] - Bm[k] for k in ks], float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=100 * d.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), p=max(p, 1 / B), n=len(d))


def fmt_sr(x):
    return f"{x['sr']:.1f} [{x['lo']:.0f},{x['hi']:.0f}]" if x else "-"


def fmt_d(x):
    if not x:
        return "-"
    star = "**" if x["p"] < 0.05 else ""
    return f"{star}{x['diff']:+.1f}{star} [{x['lo']:+.0f},{x['hi']:+.0f}]"


def md_table(header, rows_):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows_:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def fisher_p(k1, n1, k2, n2):
    from scipy.stats import fisher_exact
    return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj


def erasure_analysis(rows, types):
    """U(t,a) = SR_t(random erasers) - SR_t(erase a). Returns per type: per-cell table and grouped means."""
    out = {}
    attrs = ALL_OBJ + ["gripper"]
    for ty in types:
        R = [r for r in rows if r["type"] == ty and r["cond"] == "std" and r["erase"] != "none"]
        if not R:
            continue
        cells, ps = {}, []
        for t in range(10):
            rnd = [r["success"] for r in R if r["task"] == t and r["erase"].startswith("rand")]
            for a in attrs:
                s = [r["success"] for r in R if r["task"] == t and r["erase"] == a]
                if not s or not rnd:
                    continue
                U = 100 * (np.mean(rnd) - np.mean(s))
                p = fisher_p(sum(rnd), len(rnd), sum(s), len(s))
                cells[(t, a)] = dict(U=U, p=p, n=len(s)); ps.append(((t, a), p))
        if ps:
            adj = holm([p for _, p in ps])
            for (k, _), pa in zip(ps, adj):
                cells[k]["p_holm"] = pa
                cells[k]["used"] = bool(pa < 0.05 and cells[k]["U"] > 0)
        grp = {}
        for a in ALL_OBJ:
            nd = [t for t in range(10) if a in NEEDED[t]]; un = [t for t in range(10) if a not in NEEDED[t]]
            for name, ts in (("needed", nd), ("unneeded", un)):
                rnd = [r["success"] for r in R if r["task"] in ts and r["erase"].startswith("rand")]
                s = [r["success"] for r in R if r["task"] in ts and r["erase"] == a]
                if rnd and s:
                    grp[(a, name)] = dict(U=100 * (np.mean(rnd) - np.mean(s)), p=fisher_p(sum(rnd), len(rnd), sum(s), len(s)), n=len(s))
        # pooled over all (task, unneeded object) / (task, needed object) cells
        for name in ("needed", "unneeded"):
            rnd_all, s_all = [], []
            for t in range(10):
                objs = NEEDED[t] if name == "needed" else [o for o in ALL_OBJ if o not in NEEDED[t]]
                rnd = [r["success"] for r in R if r["task"] == t and r["erase"].startswith("rand")]
                for a in objs:
                    s = [r["success"] for r in R if r["task"] == t and r["erase"] == a]
                    if s:
                        s_all += s; rnd_all += rnd
            if s_all:
                grp[("ALL", name)] = dict(U=100 * (np.mean(rnd_all) - np.mean(s_all)), n=len(s_all))
        g = [r["success"] for r in R if r["erase"] == "gripper"]
        rnd = [r["success"] for r in R if r["erase"].startswith("rand")]
        grp[("gripper", "all")] = dict(U=100 * (np.mean(rnd) - np.mean(g)) if g else np.nan, n=len(g))
        sr_rand = 100 * np.mean(rnd) if rnd else np.nan
        out[ty] = dict(cells=cells, groups=grp, sr_random=sr_rand)
    return out


def diagnosis(er, r2):
    """Label each (task, movable object) cell. in_z from the pooled probe R^2 (>= 0.5)."""
    lab = {}
    for t in range(10):
        for a in ALL_OBJ:
            c = er["cells"].get((t, a))
            if c is None:
                continue
            needed = a in NEEDED[t]; inz = r2.get(a, 0) >= 0.5; used = c.get("used", False)
            if needed:
                lab[(t, a)] = "working" if (inz and used) else ("form1" if inz else "form2")
            else:
                lab[(t, a)] = "wrongly_used" if used else "ignored_ok"
    return lab



ND_TASKS = [t for t in range(10) if NEEDED[t]]


def paired_cond(rows, ty, ca, cb, B=5000, seed=0, tasks=None):
    """Within one policy type: SR(cond a) - SR(cond b) on the matched (seed, task, init) set."""
    def get(c):
        return {(r["seed"], r["task"], r["init"]): r["success"] for r in rows
                if r["type"] == ty and r["cond"] == c and r["erase"] == "none" and (tasks is None or r["task"] in tasks)}
    A, Bm = get(ca), get(cb)
    ks = sorted(set(A) & set(Bm))
    if not ks:
        return None
    a = np.array([A[k] for k in ks], float); b = np.array([Bm[k] for k in ks], float); d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(sr_a=100 * a.mean(), sr_b=100 * b.mean(), diff=100 * d.mean(), lo=100 * np.percentile(bs, 2.5),
                hi=100 * np.percentile(bs, 97.5), p=max(p, 1 / B), n=len(d))


def sr_on(rows, ty, cond, keys=None, tasks=None, erase="none"):
    s = [r["success"] for r in rows if r["type"] == ty and r["cond"] == cond and r["erase"] == erase
         and (tasks is None or r["task"] in tasks) and (keys is None or (r["seed"], r["task"], r["init"]) in keys)]
    if not s:
        return None
    k, n = sum(s), len(s); lo, hi = wilson(k, n)
    return dict(sr=100 * k / n, lo=100 * lo, hi=100 * hi, n=n)


def keyset(rows, types, conds, tasks=None, erase="none"):
    """(seed, task, init) present for every (type, cond) combination -> fully matched comparison set."""
    S = None
    for t in types:
        for c in conds:
            k = {(r["seed"], r["task"], r["init"]) for r in rows if r["type"] == t and r["cond"] == c
                 and r["erase"] == erase and (tasks is None or r["task"] in tasks)}
            S = k if S is None else S & k
    return S or set()

if __name__ == "__main__":
    rows = load()
    print(len(rows), "episodes")
    types = sorted(set(r["type"] for r in rows))
    conds = sorted(set(r["cond"] for r in rows))
    T = sr_table(rows, types, conds)
    for k, v in T.items():
        print(k, fmt_sr(v), v["n"])
