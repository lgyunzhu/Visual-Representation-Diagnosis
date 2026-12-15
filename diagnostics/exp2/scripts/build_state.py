"""Step 1: build per-frame state tables for all 500 LIBERO-Goal demos.

Alignment (Phase 0, verified there): stored obs[t] was recorded after actions[t] from states[t], so the
sim state of frame t is states[t+1]; the last frame (no stored state) is dropped. A training sample for
frame t (t = 0..T-2) is the chunk actions[t+1 : t+1+K] (built at training time).
Fixture poses are not in the state vector: they are recovered from each demo's model_file.

Writes $ROOT/state/task{tid}.npz with arrays
  raw [N,42] (RAW_LAYOUT), obj_pos [N,7,3], demo [N], frame [N], plus actions_d{demo} [T,7].
Validation -> reports/state_stats.md (+ state_validation.json).
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
import h5py
from src.common import (TASKS, STATE_DIR, REPORTS, OBJ_NAMES, RAW_NAMES, MOVABLE, hdf5_path, make_env, get_suite,
                        demo_fixture_layout, apply_fixture_layout, StateReader, save_json, load_json)

P0_GT = os.path.join(os.environ.get("SCRATCH", ""), "phase0", "data", "derived", "gt_state")


def extract(tid):
    suite = get_suite()
    env = make_env(tid, suite=suite, use_camera_obs=False)
    env.seed(0); env.reset()
    rd = StateReader(env)
    out = dict(raw=[], obj_pos=[], demo=[], frame=[])
    acts = {}
    val = dict(ee_err_max=0.0, joint_err_max=0.0, p0_obj_err_max=0.0, p0_checked=[])
    with h5py.File(hdf5_path(TASKS[tid]), "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for dk in demos:
            di = int(dk.split("_")[1])
            g = f["data"][dk]
            states = g["states"][:]; actions = g["actions"][:].astype(np.float32); T = len(actions)
            apply_fixture_layout(env, demo_fixture_layout(g.attrs["model_file"]))
            base = None
            for t in range(T - 1):
                env.env.sim.set_state_from_flattened(states[t + 1]); env.env.sim.forward()
                r = rd.read()
                if base is None:
                    base = env.env.sim.data.body_xpos[rd.base_bid].copy()
                out["raw"].append(r["raw"]); out["obj_pos"].append(r["obj_pos"])
                out["demo"].append(di); out["frame"].append(t)
                # validation against stored obs (stored ee_pos / joint_states are world frame / rad)
                val["ee_err_max"] = max(val["ee_err_max"], float(np.abs(r["ee_pos"] + base - g["obs/ee_pos"][t]).max()))
                val["joint_err_max"] = max(val["joint_err_max"], float(np.abs(r["joints"] - g["obs/joint_states"][t]).max()))
            acts[f"actions_d{di}"] = actions
            # compare with Phase 0 GT (movable objects, world frame) for 3 demos per task
            if di in (0, 25, 49):
                p0 = np.load(os.path.join(P0_GT, f"{TASKS[tid]}_{di}.npz"))
                oo = p0["other_objs"]          # [bowl pos(3), cheese pos+rot(9), bottle pos+rot(9), plate pos(3)]
                p0pos = {"bowl": oo[:, 0:3], "cream_cheese": oo[:, 3:6], "wine_bottle": oo[:, 12:15], "plate": oo[:, 21:24]}
                mine = np.array(out["obj_pos"][-(T - 1):])
                for o in MOVABLE:
                    e = float(np.abs(mine[:, OBJ_NAMES.index(o)] + base - p0pos[o]).max())
                    val["p0_obj_err_max"] = max(val["p0_obj_err_max"], e)
                ee_p0 = float(np.abs(np.array(out["raw"][-(T - 1):])[:, 7:10] + base - p0["gripper"][:, :3]).max())
                val["p0_checked"].append(dict(demo=di, ee_err=ee_p0))
            print(f"task {tid} demo {di} T={T}", flush=True)
    env.close()
    os.makedirs(STATE_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(STATE_DIR, f"task{tid}.npz"),
                        raw=np.array(out["raw"], np.float32), obj_pos=np.array(out["obj_pos"], np.float32),
                        demo=np.array(out["demo"]), frame=np.array(out["frame"]), base=base, **acts)
    save_json(val, os.path.join(STATE_DIR, f"task{tid}_validation.json"))
    print("validation", val)


def stats():
    lines = ["# State table statistics (Step 1)", "",
             "All values in the robot base frame, meters / radians. `rel_*` = object position minus end-effector position.", ""]
    lines += ["## Validation", "", "| task | max |ee - stored ee_pos| (m) | max |joints - stored| (rad) | max |movable obj - Phase 0 GT| (m, demos 0/25/49) |",
              "|---|---|---|---|"]
    allraw = []
    for tid in range(10):
        v = load_json(os.path.join(STATE_DIR, f"task{tid}_validation.json"))
        lines.append(f"| {tid + 1} | {v['ee_err_max']:.2e} | {v['joint_err_max']:.2e} | {v['p0_obj_err_max']:.2e} |")
        allraw.append(np.load(os.path.join(STATE_DIR, f"task{tid}.npz"))["raw"])
    X = np.concatenate(allraw)
    lines += ["", f"## Input dimensions over the whole dataset ({len(X)} frames, 500 demos)", "",
              "| dim | mean | std | min | max |", "|---|---|---|---|---|"]
    for j, n in enumerate(RAW_NAMES):
        lines.append(f"| {n} | {X[:, j].mean():.4f} | {X[:, j].std():.4f} | {X[:, j].min():.4f} | {X[:, j].max():.4f} |")
    lines += ["", "## Spread of object start positions across the 50 demos (frame 0)", "",
              "Per task and object: std of x / y over demos (cm) and max distance from the mean start position (cm).", "",
              "| task | " + " | ".join(OBJ_NAMES) + " |", "|---|" + "---|" * len(OBJ_NAMES)]
    spread = {}
    for tid in range(10):
        z = np.load(os.path.join(STATE_DIR, f"task{tid}.npz"))
        p0 = z["obj_pos"][z["frame"] == 0]                # [50,7,3]
        cells = []
        for k, o in enumerate(OBJ_NAMES):
            xy = p0[:, k, :2]
            dmax = np.linalg.norm(xy - xy.mean(0), axis=1).max() * 100
            sd = xy.std(0) * 100
            cells.append(f"{sd[0]:.2f}/{sd[1]:.2f}, max {dmax:.2f}")
            spread[f"{tid}_{o}"] = dict(std_x_cm=float(sd[0]), std_y_cm=float(sd[1]), max_dev_cm=float(dmax))
        lines.append(f"| {tid + 1} | " + " | ".join(cells) + " |")
    save_json(spread, os.path.join(REPORTS, "state_start_spread.json"))
    open(os.path.join(REPORTS, "state_stats.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    if a.stats:
        stats()
    else:
        t0 = time.time(); extract(a.task); print("time", time.time() - t0)
