"""Step 4: plan the paired displacements once (shared by every arm), with the required checks.

  python scripts/plan_displacements.py --task 1            # plans for one task -> $ROOT/eval/plans/task1.json
  python scripts/plan_displacements.py --collect           # merge, checks -> configs/displacement_plans.json, reports/displacement_checks.md
  python scripts/plan_displacements.py --render --task 1   # one rendered frame per distance (visual inspection)
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
from src.common import (MOVE_TASKS, ROLES, unneeded_obj, make_env, get_suite, StateReader, EVAL_DIR, CONFIGS, REPORTS,
                        RAW_NAMES, OBJ_NAMES, save_json, load_json, TASKS)
from src.displace import Displacer, plan_rng

CONDS = {"nd3": ("picked", 0.03), "nd6": ("picked", 0.06), "nd10": ("picked", 0.10), "un6": ("unneeded", 0.06)}
N_INIT = 30
PLAN_DIR = os.path.join(EVAL_DIR, "plans")


def start(env, init_states, tid, idx):
    env.seed(1000 * tid + idx); env.reset(); env.set_init_state(init_states[idx])
    for _ in range(5):
        env.step(np.zeros(7))


def plan_task(tid, inits=range(N_INIT)):
    suite = get_suite()
    env = make_env(tid, suite=suite, use_camera_obs=False)
    init_states = suite.get_task_init_states(tid)
    env.seed(0); env.reset()
    dp = Displacer(env); rd = StateReader(env)
    out = {}
    det_err = 0.0
    for idx in inits:
        start(env, init_states, tid, idx)
        for _ in range(10):                      # settled standard start (exactly what the std condition sees)
            env.step(np.zeros(7))
        ref = rd.read()["raw"]
        for cond, (role, dist) in CONDS.items():
            start(env, init_states, tid, idx)
            raw_pre = rd.read()["raw"]
            o = ROLES[tid]["picked"] if role == "picked" else unneeded_obj(tid)
            p = dp.plan(o, dist, plan_rng(tid, idx, cond))
            if p["feasible"]:
                raw1 = rd.read()["raw"]
                diff = raw1 - ref                    # displaced+settled vs settled standard start
                k = OBJ_NAMES.index(o)
                rel_moved = diff[21 + 3 * k: 21 + 3 * k + 2]
                others = np.delete(diff, list(range(21 + 3 * k, 21 + 3 * k + 3)))
                p["state_change"] = dict(rel_moved_xy=rel_moved.tolist(),
                                         rel_moved_err_m=float(np.abs(rel_moved - [p["dx"], p["dy"]]).max()),
                                         max_other_change=float(np.abs(others).max()),
                                         argmax_other=RAW_NAMES[[i for i in range(len(diff)) if not (21 + 3 * k <= i < 21 + 3 * k + 3)][int(np.abs(others).argmax())]])
            out[f"{tid}|{idx}|{cond}"] = p
        start(env, init_states, tid, idx)
        for _ in range(10):
            env.step(np.zeros(7))
        det_err = max(det_err, float(np.abs(rd.read()["raw"] - ref).max()))   # determinism of the episode start
        print(f"task {tid} init {idx}: " + " ".join(f"{c}:{out[f'{tid}|{idx}|{c}']['feasible']}" for c in CONDS), flush=True)
    os.makedirs(PLAN_DIR, exist_ok=True)
    tag = "" if list(inits) == list(range(N_INIT)) else f"_i{min(inits)}-{max(inits)}"
    save_json(dict(plans=out, determinism_max_abs_err=det_err), os.path.join(PLAN_DIR, f"task{tid}{tag}.json"))
    env.close()


def collect():
    from scipy import stats as st
    plans, det = {}, {}
    import glob
    for fn in sorted(glob.glob(os.path.join(PLAN_DIR, "task*.json"))):
        z = load_json(fn)
        plans.update(z["plans"]); det[os.path.basename(fn)] = z["determinism_max_abs_err"]
    n_init = len(set(int(k.split("|")[1]) for k in plans))
    save_json(plans, os.path.join(CONFIGS, "displacement_plans.json"))
    L = ["# Displacement checks (Step 4)", "",
         f"Plans for tasks {[t + 1 for t in MOVE_TASKS]} (report numbering), starting states 0-{n_init - 1} (0-29 exploratory, 30-49 confirmation), conditions {list(CONDS)}.",
         "Every arm re-applies exactly these displacement vectors (paired design).", "",
         "## Feasibility pass rate (feasible / attempted (task, start) pairs)", "",
         "| task | object (needed) | nd3 | nd6 | nd10 | un6 (object) | mean tries nd6 |", "|---|---|---|---|---|---|---|"]
    for tid in MOVE_TASKS:
        row = [f"{tid + 1}", ROLES[tid]["picked"]]
        for c in CONDS:
            ps = [plans[f"{tid}|{i}|{c}"] for i in range(n_init)]
            row.append(f"{sum(p['feasible'] for p in ps)}/{n_init}" + (f" ({unneeded_obj(tid)})" if c == "un6" else ""))
        tr = [plans[f"{tid}|{i}|nd6"]["tries"] for i in range(n_init) if plans[f"{tid}|{i}|nd6"]["feasible"]]
        row.append(f"{np.mean(tr):.1f}" if tr else "-")
        L.append("| " + " | ".join(row) + " |")
    feas = [p for p in plans.values() if p["feasible"]]
    rb = max(p["readback_err_m"] for p in feas)
    sxy = max(p["settle_xy_m"] for p in feas); sdz = max(abs(p["settle_dz_m"]) for p in feas)
    rel = max(p["state_change"]["rel_moved_err_m"] for p in feas)
    oth = max(p["state_change"]["max_other_change"] for p in feas)
    oth_names = sorted(set(p["state_change"]["argmax_other"] for p in feas if p["state_change"]["max_other_change"] > 1e-3))
    ang = np.array([p["angle"] for p in feas])
    ks = st.kstest(ang / (2 * np.pi), "uniform")
    reasons = {}
    for p in plans.values():
        for r in p["reject_reasons"]:
            reasons[r.split(":")[0]] = reasons.get(r.split(":")[0], 0) + 1
    L += ["", "## Checks", "",
          f"- Read-back: max |object position - requested position| right after the edit = {rb * 1000:.3f} mm (required < 1 mm).",
          f"- After 10 settle steps: max xy drift {sxy * 1000:.2f} mm (limit 2 mm), max |dz| {sdz * 1000:.2f} mm (limit 5 mm) over accepted plans.",
          f"- Policy input check: the moved object's `rel` x,y changed by the requested vector up to {rel * 1000:.2f} mm; "
          f"max change of any OTHER input dimension = {oth * 1000:.2f} mm/mrad (dims above 1e-3: {oth_names or 'none'}).",
          f"- Direction angles of accepted plans: n = {len(ang)}, KS test vs uniform on [0, 2pi): D = {ks.statistic:.3f}, p = {ks.pvalue:.3f}. "
          "(Rejection makes accepted angles slightly non-uniform when some directions collide; this is expected.)",
          f"- Rejection reasons over all tries: {reasons}.",
          f"- Determinism of the episode start (same seed, repeated reset): max abs difference of the state vector = {max(det.values()):.2e}.",
          "- Reachability cannot be checked directly (limitation): a feasible displacement may still put the object where the arm cannot grasp or place it well.",
          ""]
    hist, _ = np.histogram(ang, bins=8, range=(0, 2 * np.pi))
    L.append(f"- Angle histogram (8 bins of 45 deg): {hist.tolist()}")
    open(os.path.join(REPORTS, "displacement_checks.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def render(tid):
    import imageio
    suite = get_suite()
    env = make_env(tid, res=256, suite=suite, use_camera_obs=True)
    inits = suite.get_task_init_states(tid)
    env.seed(0); env.reset()
    dp = Displacer(env)
    plans = load_json(os.path.join(CONFIGS, "displacement_plans.json"))
    frames = []
    idx = 0
    for cond in ["std", "nd3", "nd6", "nd10", "un6"]:
        start(env, inits, tid, idx)
        if cond != "std":
            p = plans[f"{tid}|{idx}|{cond}"]
            if p["feasible"]:
                dp.apply(p["obj"], np.array([p["dx"], p["dy"]]))
        obs = env.env._get_observations(force_update=True)
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1]))
    img = np.concatenate(frames, 1)
    imageio.imwrite(os.path.join(REPORTS, f"displacement_frames_task{tid + 1}.png"), img)
    print("saved; order: std, nd3, nd6, nd10, un6")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--inits", default=None, help="e.g. 30-49")
    a = ap.parse_args()
    if a.collect:
        collect()
    elif a.render:
        render(a.task)
    else:
        inits = range(N_INIT) if a.inits is None else range(int(a.inits.split("-")[0]), int(a.inits.split("-")[1]) + 1)
        t0 = time.time(); plan_task(a.task, inits); print("time", time.time() - t0)
