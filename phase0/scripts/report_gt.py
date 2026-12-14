"""Writes configs/task_object_map.json and appends the object list, task->target map and the GT
validation summary (Step 3) to reports/data_inspection.md. Run after extract_gt_state.py."""
import os, sys, json, glob
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
from src.common import TASKS, CONFIGS, REPORTS, OUT, GT_DIR, save_json, load_json
from src.gt import TASK_TARGET, MOVABLE, SYMMETRIC, ARTIC_JOINTS, group_layout, GROUPS

tmap = {t: dict(task_id=i, target=TASK_TARGET[t][0], kind=TASK_TARGET[t][1], ambiguous=TASK_TARGET[t][2],
                note=TASK_TARGET[t][3]) for i, t in enumerate(TASKS)}
save_json(tmap, os.path.join(CONFIGS, "task_object_map.json"))
stats = load_json(os.path.join(GT_DIR, "norm_stats.json"))["stats"]
L = group_layout()
lines = ["\n## Scene objects (identical in all 10 LIBERO-Goal tasks; read from the env)\n",
         f"- movable objects (free joints): {', '.join(MOVABLE)} (rotation-symmetric -> position only: {', '.join(sorted(SYMMETRIC))})",
         "- fixtures: wooden_cabinet_1 (3 drawers, slide joints top/middle/bottom_level), flat_stove_1 (knob hinge `flat_stove_1_button`), wine_rack_1, main_table",
         "- fixture placements are randomised per episode inside the MJCF (+-1 cm) and are not part of the 79-d state vector [time, qpos(41), qvel(37)]",
         "\n## Task -> target object map (`configs/task_object_map.json`) -- PLEASE REVIEW\n",
         "| id | task | target | kind | ambiguous? | note |", "|---|---|---|---|---|---|"]
for t, v in tmap.items():
    lines.append(f"| {v['task_id']} | {t} | `{v['target']}` | {v['kind']} | {'**YES**' if v['ambiguous'] else 'no'} | {v['note']} |")
lines += ["\n## GT attribute groups (per frame, aligned with dataset frame index; last frame of each demo dropped)\n"]
for g in GROUPS:
    lines.append(f"- **{g}** ({len(L[g])}-d): {', '.join(L[g])}")
    if stats[g]["excluded_near_constant"]:
        lines.append(f"  - excluded as near-constant (raw std < 1e-3): {', '.join(stats[g]['excluded_near_constant'])}")
lines.append("- target_obj orientation dims are valid only for non-symmetric movable targets (wine bottle, cream cheese); other_objs masks out the task's own target object.")
lines.append("- normalisation: z-score with stats from policy-seed-0 (demos 0-9) + probe-train (30-44) demos, valid entries only (`data/derived/gt_state/norm_stats.json`).")
# validation summary
rows, rep, fin = [], [], []
for f in sorted(glob.glob(os.path.join(OUT, "step3_gt_validation", "*.json"))):
    r = load_json(f)
    for k, v in r["demos"].items():
        rows.append(v)
    rep += [(r["task"], k, v["replay_success"]) for k, v in r["replay"].items()]
    fin += [(r["task"], k, v) for k, v in r["stored_final_success"].items()]
dropped = load_json(os.path.join(GT_DIR, "dropped_demos.json"))["dropped"]
lines += ["\n## GT validation (Step 3)\n",
          f"- demos processed: {len(rows)}; dropped (ee > 2 mm, joints > 2e-3 rad or image mean-abs-diff > 5/255 on 5 sampled frames): **{len(dropped)}** {dropped if dropped else ''}",
          f"- state-reconstruction error over all valid frames: max ee-pos error {max(r['ee_err_max'] for r in rows) * 1000:.2f} mm, max joint error {max(r['joint_err_max'] for r in rows):.2e} rad, image mean-abs-diff max {max(r['img_err_max'] for r in rows):.2f} / median {np.median([r['img_err_max'] for r in rows]):.2f} (0-255 scale)",
          f"- open-loop action replay from states[0] (3 random demos per task): **{sum(x[2] for x in rep)}/{len(rep)} = {100 * np.mean([x[2] for x in rep]):.0f}%** success; failures: {[(t, k) for t, k, s in rep if not s]}",
          f"- success predicate on each demo's stored final state: {sum(x[2] for x in fin)}/{len(fin)} (False for: {[(t, k) for t, k, s in fin if not s]})",
          "- trajectory plot: `$SCRATCH/phase0/outputs/step3_gt_validation/traj_put_the_bowl_on_the_plate_0.png` (smooth; bowl lifted ~10 cm and placed on the plate; gripper closes on grasp and reopens)"]
with open(os.path.join(REPORTS, "data_inspection.md"), "a") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
