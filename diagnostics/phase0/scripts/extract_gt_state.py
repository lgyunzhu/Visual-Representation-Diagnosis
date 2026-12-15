"""Step 3: GT state extraction + validation.

Stage `extract` (per task, CPU, OSMesa):
  - for every demo: set the simulator to stored states (no action replay; see src/gt.py for the
    t -> states[t+1] alignment) and read attribute groups; write raw per-demo npz.
  - validation A (all frames): state-derived ee position / joints vs stored obs.
  - validation B (5 frames per demo): render at the aligned state and compare with stored images.
  - validation C (3 demos per task): open-loop action replay from states[0]; record success.
Stage `normalize` (after all tasks): z-score stats from policy-seed-0 (0-9) + probe-train (30-44)
  demos only; add normalised arrays to every npz; write stats + dropped-demo list.
Stage `plot`: plot one demo's GT trajectories.
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import h5py
from src.common import (TASKS, hdf5_path, make_env, get_suite, GT_DIR, OUT, ENV_OBS_KEYS,
                        demo_fixture_layout, apply_fixture_layout,
                        DATA_OBS_KEYS, policy_demos, PROBE_TRAIN, save_json, load_json, seed_all, CONFIGS)
from src.gt import GTReader, GROUPS, group_layout, task_masks, TASK_TARGET

EE_TOL = 2e-3      # m
JOINT_TOL = 2e-3   # rad
NEAR_CONST_STD = 1e-3       # m / rad: position & joint dims below this std are excluded
NEAR_CONST_STD_ROT = 1e-2   # rot6d units (~0.6 deg): resting-object tilt noise excluded (set after the first probe run, see phase0/README.md section 7)
IMG_TOL = 5.0      # mean abs pixel diff (0-255); with the demo's fixture layout applied diffs are ~0.5-1.5
VAL_DIR = os.path.join(OUT, "step3_gt_validation")


def extract_task(tid, n_img_frames=5, n_replay=3, seed=0):
    seed_all(seed)
    task = TASKS[tid]
    os.makedirs(GT_DIR, exist_ok=True); os.makedirs(VAL_DIR, exist_ok=True)
    suite = get_suite()
    env = make_env(tid, suite=suite, use_camera_obs=True)
    env.reset()
    reader = GTReader(env)
    masks = task_masks(task)
    rng = np.random.default_rng(seed + tid)
    report = dict(task=task, demos={})
    f = h5py.File(hdf5_path(task), "r")
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
    for dk in demos:
        di = int(dk.split("_")[1])
        g = f["data"][dk]
        states = g["states"][:]; actions = g["actions"][:]; T = len(actions)
        layout = demo_fixture_layout(g.attrs["model_file"])
        apply_fixture_layout(env, layout)        # fixture poses are not in the state vector
        # obs[t] <-> states[t+1]. The last frame (t=T-1) has no stored state; a one-step action replay
        # does NOT reproduce it (controller internals are not in the state vector), so frame T-1 is
        # dropped from every demo for all uses (GT, features, policy). Valid frames: 0..T-2.
        Tv = T - 1
        aligned = states[1:]                                              # aligned[t] produced obs[t]
        vals = {gname: [] for gname in GROUPS}
        for t in range(Tv):
            reader.set_state(aligned[t])
            r = reader.read(task)
            for gname in GROUPS:
                vals[gname].append(r[gname])
        vals = {k: np.array(v, dtype=np.float64) for k, v in vals.items()}
        # validation A
        ee_err = np.abs(vals["gripper"][:, :3] - g["obs/ee_pos"][:Tv]).max(1)
        jt_err = np.abs(vals["joints"] - g["obs/joint_states"][:Tv]).max(1)
        # validation B
        img_frames = np.unique(np.linspace(0, Tv - 1, n_img_frames).astype(int))
        img_err = {}
        for t in img_frames:
            obs = env.set_init_state(aligned[t])
            for cam in ENV_OBS_KEYS:
                img_err[f"{cam}_{t}"] = float(np.abs(obs[ENV_OBS_KEYS[cam]].astype(np.float64)
                                                     - g["obs"][DATA_OBS_KEYS[cam]][t]).mean())
        drop_reasons = []
        if ee_err.max() > EE_TOL: drop_reasons.append(f"ee_err_max={ee_err.max():.4g}")
        if jt_err.max() > JOINT_TOL: drop_reasons.append(f"joint_err_max={jt_err.max():.4g}")
        if max(img_err.values()) > IMG_TOL: drop_reasons.append(f"img_err_max={max(img_err.values()):.3g}")
        np.savez_compressed(os.path.join(GT_DIR, f"{task}_{di}.npz"),
                            **{k: v.astype(np.float32) for k, v in vals.items()},
                            **{f"{k}_mask": masks[k] for k in GROUPS},
                            T=Tv, T_orig=T, task_id=tid, demo=di)
        report["demos"][di] = dict(T=Tv, T_orig=T, ee_err_max=float(ee_err.max()), joint_err_max=float(jt_err.max()),
                                   img_err=img_err, img_err_max=max(img_err.values()),
                                   max_step_jump={k: float(np.abs(np.diff(v, axis=0)).max()) for k, v in vals.items()},
                                   drop=bool(drop_reasons), drop_reasons=drop_reasons)
        print(f"[{task}] demo {di} T={T} ee={ee_err.max():.2e} jt={jt_err.max():.2e} img={max(img_err.values()):.2f} drop={drop_reasons}", flush=True)
    # validation C: open-loop action replay (no camera rendering needed -> separate env)
    env.close()
    env_nc = make_env(tid, suite=suite, use_camera_obs=False)
    env_nc.reset()
    replay_ids = sorted(rng.choice(len(demos), n_replay, replace=False).tolist())
    rep = {}
    for di in replay_ids:
        g = f["data"][f"demo_{di}"]
        env_nc.reset()
        apply_fixture_layout(env_nc, demo_fixture_layout(g.attrs["model_file"]))
        env_nc.set_init_state(g["states"][0])
        succ, first = False, None
        for t, a in enumerate(g["actions"][:]):
            _, _, done, _ = env_nc.step(a)
            if env_nc.check_success():
                succ, first = True, t
                break
        # final-state check with the stored last state too (sanity of success predicate)
        rep[di] = dict(replay_success=succ, success_step=first, T=len(g["actions"]))
        print(f"[{task}] replay demo {di}: success={succ} at {first}", flush=True)
    # success predicate on the stored final state (should be True for every demo)
    stored_final = {}
    for dk in demos:
        g = f["data"][dk]
        apply_fixture_layout(env_nc, demo_fixture_layout(g.attrs["model_file"]))
        env_nc.set_init_state(g["states"][-1])
        stored_final[int(dk.split("_")[1])] = bool(env_nc.check_success())
    report["replay"] = rep
    report["stored_final_success"] = stored_final
    env_nc.close(); f.close()
    save_json(report, os.path.join(VAL_DIR, f"{task}.json"))


def normalize():
    L = group_layout()
    stat_demos = sorted(set(policy_demos(0)) | set(PROBE_TRAIN))
    acc = {g: [] for g in GROUPS}; accm = {g: [] for g in GROUPS}
    for task in TASKS:
        for di in stat_demos:
            z = np.load(os.path.join(GT_DIR, f"{task}_{di}.npz"))
            tm = task_masks(task)                  # recomputed (idempotent re-runs)
            for g in GROUPS:
                acc[g].append(z[g].astype(np.float64)); accm[g].append(np.broadcast_to(tm[g], z[g].shape))
    stats = {}
    for g in GROUPS:
        X = np.concatenate(acc[g]); M = np.concatenate(accm[g])
        mean = np.array([X[M[:, j], j].mean() if M[:, j].any() else 0.0 for j in range(X.shape[1])])
        std = np.array([X[M[:, j], j].std() if M[:, j].any() else 1.0 for j in range(X.shape[1])])
        thr = np.array([NEAR_CONST_STD_ROT if "rot6d" in n else NEAR_CONST_STD for n in L[g]])
        near_const = std < thr                     # physically constant dims (sub-mm / sub-degree noise): excluded
        std = np.maximum(std, 1e-6)
        stats[g] = dict(mean=mean.tolist(), std=std.tolist(), names=L[g], valid=(~near_const).tolist(),
                        excluded_near_constant=[n for n, c in zip(L[g], near_const) if c])
    save_json(dict(stats=stats, stat_demos=stat_demos, note="z-score stats from policy-seed-0 + probe-train demos only, valid (masked) entries only"),
              os.path.join(GT_DIR, "norm_stats.json"))
    dropped = []
    for task in TASKS:
        rep = load_json(os.path.join(VAL_DIR, f"{task}.json"))
        for di, r in rep["demos"].items():
            if r["drop"]:
                dropped.append(dict(task=task, demo=int(di), reasons=r["drop_reasons"]))
        for fn in sorted(os.listdir(GT_DIR)):
            if not (fn.startswith(task + "_") and fn.endswith(".npz")) or not fn[len(task) + 1:-4].isdigit():
                continue
            p = os.path.join(GT_DIR, fn)
            z = dict(np.load(p))
            tm = task_masks(task)
            for g in GROUPS:
                z[f"{g}_mask"] = tm[g] & np.array(stats[g]["valid"])
                m = np.array(stats[g]["mean"]); s = np.array(stats[g]["std"])
                z[f"{g}_norm"] = (((z[g] - m) / s) * z[f"{g}_mask"]).astype(np.float32)
            np.savez_compressed(p, **z)
    save_json(dict(dropped=dropped), os.path.join(GT_DIR, "dropped_demos.json"))
    print("dropped:", dropped)


def plot(task_id=8, demo=0):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    task = TASKS[task_id]; z = np.load(os.path.join(GT_DIR, f"{task}_{demo}.npz")); L = group_layout()
    fig, axs = plt.subplots(len(GROUPS), 1, figsize=(10, 14))
    for ax, g in zip(axs, GROUPS):
        for j in range(z[g].shape[1]):
            ax.plot(z[g][:, j], label=L[g][j], lw=1)
        ax.set_title(f"{g} (raw)"); ax.legend(fontsize=5, ncol=4)
    plt.tight_layout(); os.makedirs(VAL_DIR, exist_ok=True)
    plt.savefig(os.path.join(VAL_DIR, f"traj_{task}_{demo}.png"), dpi=90)
    for g in GROUPS:
        d = np.abs(np.diff(z[g], axis=0))
        print(g, "range", np.round(z[g].min(0), 3).tolist(), np.round(z[g].max(0), 3).tolist(), "max step", np.round(d.max(0), 4).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "normalize", "plot"], required=True)
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--demo", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "extract":
        save_json(dict(EE_TOL=EE_TOL, JOINT_TOL=JOINT_TOL, IMG_TOL=IMG_TOL, n_img_frames=5, n_replay=3, seed=0,
                       task_target={k: v[:3] for k, v in TASK_TARGET.items()}), os.path.join(CONFIGS, "gt_extract.json"))
        t0 = time.time(); extract_task(a.task); print("time", time.time() - t0)
    elif a.stage == "normalize":
        normalize()
    else:
        plot(a.task if a.task is not None else 8, a.demo)
