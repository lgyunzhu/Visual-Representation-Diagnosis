"""Mechanism diagnostic: where does the policy close the gripper when the needed object is moved 6 cm?

For each (run, task, start), pair the nd6 episode with the standard episode (same seed, same start). With e = end-effector xy at
the first close-gripper command and d = displacement of the picked object:
    f = ((e_nd6 - e_std) . d) / |d|^2       (f = 1: grasp point followed the object; f = 0: went to the old place)
    perp = |component of (e_nd6 - e_std) orthogonal to d| (cm)
-> reports/trace.md, reports/trace.json
"""
import os, sys, json
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
from src.common import EVAL_DIR, REPORTS, MOVE_TASKS, ROLES, save_json

recs = [json.loads(l) for l in open(os.path.join(EVAL_DIR, "trace.jsonl"))]
idx = {(r["run"], r["task"], r["init"], r["cond"]): r for r in recs}
arm_of = lambda run: run.rsplit("_all_s", 1)[0]
res = {}
for (run, t, i, c), r in idx.items():
    if c != "nd6" or r["success"] is None:
        continue
    s = idx.get((run, t, i, "std"))
    if s is None or not r["trace"] or not s["trace"] or r["trace"]["ee_at_close"] is None or s["trace"]["ee_at_close"] is None:
        res.setdefault(arm_of(run), {}).setdefault("no_close", []).append(t)
        continue
    d = np.array([r["moved"]["dx"], r["moved"]["dy"]])
    sh = np.array(r["trace"]["ee_at_close"][:2]) - np.array(s["trace"]["ee_at_close"][:2])
    f = float(sh @ d / (d @ d))
    perp = float(np.linalg.norm(sh - (sh @ d / (d @ d)) * d)) * 100
    d_old = float(np.linalg.norm(sh)) * 100            # to where it would grasp the object at its OLD place
    d_new = float(np.linalg.norm(sh - d)) * 100        # to the same grasp point carried along with the object (NEW place)
    res.setdefault(arm_of(run), {}).setdefault("rows", []).append(dict(task=t, init=i, run=run, f=f, perp_cm=perp, d_old_cm=d_old, d_new_cm=d_new,
                                                                       success=r["success"], std_success=s["success"]))
L = ["# Mechanism diagnostic: grasp point when the needed object is moved 6 cm", "",
     "f = projection of (grasp point in the moved episode - grasp point in the paired standard episode) onto the displacement,",
     "divided by its length squared (grasp point = end-effector xy at the first close-gripper command). f = 1: the policy",
     "followed the object; f = 0: it went to the object's old place. Starts 0-14, seeds 0-2, 7 tasks.", "",
     "| arm | n pairs | median f | IQR f | share f > 0.75 | share f < 0.25 | median perpendicular error (cm) | no close in one of the pair |",
     "|---|---|---|---|---|---|---|---|"]
for arm in ["A0", "A1", "A1b", "A2", "A3"]:
    if arm not in res or "rows" not in res[arm]:
        continue
    f = np.array([x["f"] for x in res[arm]["rows"]]); p = np.array([x["perp_cm"] for x in res[arm]["rows"]])
    L.append(f"| {arm} | {len(f)} | {np.median(f):.2f} | {np.percentile(f, 25):.2f} - {np.percentile(f, 75):.2f} | "
             f"{(f > 0.75).mean():.2f} | {(f < 0.25).mean():.2f} | {np.median(p):.1f} | {len(res[arm].get('no_close', []))} |")
L += ["", "Per task, median f:", "", "| task | " + " | ".join(a for a in ["A0", "A1", "A2", "A3"] if a in res) + " |",
      "|---|" + "---|" * len([a for a in ["A0", "A1", "A2", "A3"] if a in res])]
for t in MOVE_TASKS:
    row = [f"{t + 1} ({ROLES[t]['picked']})"]
    for arm in ["A0", "A1", "A2", "A3"]:
        if arm in res:
            f = [x["f"] for x in res[arm].get("rows", []) if x["task"] == t]
            row.append(f"{np.median(f):.2f} (n={len(f)})" if f else "-")
    L.append("| " + " | ".join(row) + " |")
L += ["", "Distance (cm, xy) of the nd6 grasp point to the grasp point at the object's OLD place (= paired standard episode) and at",
      "its NEW place (standard grasp point + displacement; displacement 6 cm). Success rate split by which one is closer.", "",
      "| arm | median d_old | median d_new | share closer to new | SR if closer to new | SR if closer to old |", "|---|---|---|---|---|---|"]
for arm in ["A0", "A1", "A2", "A3"]:
    if arm not in res or "rows" not in res[arm]:
        continue
    rr = res[arm]["rows"]; do = np.array([x["d_old_cm"] for x in rr]); dn = np.array([x["d_new_cm"] for x in rr])
    sc = np.array([bool(x["success"]) for x in rr]); nw = dn < do
    fm = lambda m: f"{100 * sc[m].mean():.0f}% (n={m.sum()})" if m.sum() else "-"
    L.append(f"| {arm} | {np.median(do):.1f} | {np.median(dn):.1f} | {nw.mean():.2f} | {fm(nw)} | {fm(~nw)} |")
save_json(res, os.path.join(REPORTS, "trace.json"))
open(os.path.join(REPORTS, "trace.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
