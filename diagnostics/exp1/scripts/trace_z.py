"""Grasp-location diagnostic (EXP2 definition) for EXP1 vision policies, needed object moved 6 cm.

e = gripper-site xy (world frame) at the first close-gripper command (a[6] > 0). Pair each nd6 episode with the std episode
of the same (policy run, task, init) from the same eval batch. With displacement d (world xy):
    d_old = |e_nd6 - e_std|        distance to where the policy grasps the object at its OLD place
    d_new = |e_nd6 - e_std - d|    distance to the same grasp point carried along with the object (NEW place)
    f = ((e_nd6 - e_std) . d) / |d|^2
Only episodes whose moved object is the first object grasped: tasks 1,2,4,9 (single picked object), task 6 if cheese moved,
task 8 if bowl moved. Task 3 (first close is the drawer handle) and task 5 (push, no grasp) are excluded, as are moves of a
destination object (bowl in task 6, plate in task 8).
"""
import os, sys, json
sys.path.insert(0, os.path.expandvars("$REPO/exp1/scripts")); sys.path.insert(0, os.path.expandvars("$REPO/exp1"))
import numpy as np
from analyze import wilson, OUTD, REP

PICKED = {1: "bowl", 2: "bottle", 4: "bowl", 6: "cheese", 8: "bowl", 9: "bottle"}
TYPES = ["B0", "R", "A10", "E5ctrl", "E5rt"]
recs = [json.loads(l) for l in open(os.path.join(OUTD, "evals", "trace.jsonl"))]
idx = {(r["run"], r["task"], r["init"], "std" if r["move"] is None else "nd6"): r for r in recs}
rows, noclose, excluded = {t: [] for t in TYPES}, {t: 0 for t in TYPES}, {t: 0 for t in TYPES}
for (run, t, i, c), r in idx.items():
    ty = run.rsplit("_s", 1)[0]
    if c != "nd6" or ty not in TYPES or r["success"] is None:
        continue
    if t not in PICKED or r["moved"]["obj"] != PICKED[t]:
        excluded[ty] += 1; continue
    s = idx.get((run, t, i, "std"))
    if s is None or r.get("ee_close") is None or s.get("ee_close") is None:
        noclose[ty] += 1; continue
    d = np.array([r["moved"]["dx"], r["moved"]["dy"]])
    sh = np.array(r["ee_close"][:2]) - np.array(s["ee_close"][:2])
    rows[ty].append(dict(task=t, init=i, run=run, f=float(sh @ d / (d @ d)), d_old=100 * float(np.linalg.norm(sh)),
                         d_new=100 * float(np.linalg.norm(sh - d)), success=bool(r["success"]), std_success=bool(s["success"])))


def boot_ci(x, B=5000, seed=0):
    """cluster-free bootstrap over episodes for a share."""
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


L = ["## 附加诊断：抓取位置（相关物体移动 6 cm）", "",
     "定义沿用 EXP2：e = 第一次闭合夹爪指令时的夹爪 xy（世界坐标）；与同一 (run, task, init) 的 std episode 配对（同一评估批次）。"
     "d_old = |e_nd6 − e_std|（离物体旧位置对应的抓取点），d_new = |e_nd6 − e_std − d|（离随物体平移后的抓取点）。"
     "只用被移动的物体正是第一个被抓物体的 episode：任务 1、2、4、9，任务 6 移动奶酪，任务 8 移动碗；任务 3（先开抽屉）、任务 5（推，没有抓取）和移动目的地物体的 episode 不计入。"
     "init 0–9，3 个 seed。区间：比例用 Wilson。", "",
     "| 策略 | 配对数 | 闭合点更靠近新位置的比例 [95% CI] | 中位 f | 中位 d_old (cm) | 中位 d_new (cm) | 更靠近新位置时 SR | 更靠近旧位置时 SR | 未闭合（任一边） |",
     "|---|---|---|---|---|---|---|---|---|"]
out = {}
for ty in TYPES:
    R = rows[ty]
    if not R:
        continue
    nw = np.array([x["d_new"] < x["d_old"] for x in R]); sc = np.array([x["success"] for x in R])
    lo, hi = wilson(nw.sum(), len(nw))
    f = np.array([x["f"] for x in R])
    fm = lambda m: f"{100 * sc[m].mean():.0f}% (n={m.sum()})" if m.sum() else "-"
    L.append(f"| {ty} | {len(R)} | {nw.mean():.2f} [{lo:.2f}, {hi:.2f}] | {np.median(f):.2f} | "
             f"{np.median([x['d_old'] for x in R]):.1f} | {np.median([x['d_new'] for x in R]):.1f} | {fm(nw)} | {fm(~nw)} | {noclose[ty]} |")
    out[ty] = dict(n=len(R), share_new=float(nw.mean()), ci=[lo, hi], median_f=float(np.median(f)))
L += ["", "按任务的“更靠近新位置”比例：", "", "| 任务 | " + " | ".join(TYPES) + " |", "|---|" + "---|" * len(TYPES)]
for t in PICKED:
    row = [f"{t} ({PICKED[t]})"]
    for ty in TYPES:
        R = [x for x in rows[ty] if x["task"] == t]
        row.append(f"{np.mean([x['d_new'] < x['d_old'] for x in R]):.2f} (n={len(R)})" if R else "-")
    L.append("| " + " | ".join(row) + " |")
json.dump(dict(summary=out, rows=rows), open(os.path.join(REP, "trace.json"), "w"))
open(os.path.join(REP, "trace_section.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
