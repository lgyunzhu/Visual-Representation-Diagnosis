"""E5: generate demos in which NEEDED objects are moved and the arm follows them (trajectory retargeting).

For a demo of a task with needed movable objects:
  src = the object the robot manipulates first (moved by the demo), dst = needed object it is placed on
  (task 6: cheese -> bowl, task 8: bowl -> plate), otherwise dst = fixture (offset 0).
  Each needed object is shifted at t=0 by r~U(0,R) in a random direction (collision-free).
  Offset schedule added to the demo's end-effector path p_t:
    0 until the approach starts (last gripper open event before src starts moving, or t=0), ramp
    linearly to d_src until 5 steps before src starts moving, hold d_src until it moves, then ramp
    linearly to d_dst until the gripper releases it (or the end), then hold d_dst.
  Executed closed-loop in the simulator: action[:3] = a_orig[:3] + KP * (p*_{t+1} - p_now)/0.05
  (feed-forward + P correction; OSC_POSE scales action[:3] by 0.05 m), rotation and gripper actions
  are the original ones. Images/actions are recorded online; only successful episodes are kept.
--R 0 gives E5-ctrl: the same controller with zero offset (separates 'moved' from 'controller style').
Output format = render_cf (z of frames 0..T-2, gt) + 'act' [T,7] executed actions.
"""
import os, sys, json, time, argparse, zlib
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import multiprocessing as mp
sys.path.insert(0, os.path.expandvars("$REPO/exp1/scripts"))
from render_cf import out_path, encoder_loop, EXP  # noqa: E402

SRC_DST = {1: ("bowl", None), 2: ("bottle", None), 3: ("bowl", None), 4: ("bowl", None), 5: ("plate", None),
           6: ("cheese", "bowl"), 8: ("bowl", "plate"), 9: ("bottle", None)}
KP = 1.0
TOUCH = 0.003


def worker(jobs, cond, R, gpu, wid, q):
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    import h5py
    from src.common import TASKS, make_env, get_suite, hdf5_path, demo_fixture_layout, apply_fixture_layout
    from src.scene import Scene, random_dir, NEEDED
    suite = get_suite()
    cur, env, scene = None, None, None
    stats = []
    for (tid, demo, copy) in jobs:
        op = out_path("dinov2", cond, tid, demo, copy)
        failp = op + ".fail"
        os.makedirs(os.path.dirname(op), exist_ok=True)
        if os.path.exists(op) or os.path.exists(failp):
            continue
        if tid != cur:
            if env is not None:
                env.close()
            env = make_env(tid, suite=suite); env.reset(); scene = Scene(env); cur = tid
        t0 = time.time()
        with h5py.File(hdf5_path(TASKS[tid]), "r") as f:
            g = f["data"][f"demo_{demo}"]
            states = g["states"][:]; acts = g["actions"][:].astype(np.float64)
            layout = demo_fixture_layout(g.attrs["model_file"])
        T = len(acts)
        sim = scene.sim
        sid = sim.model.site_name2id("gripper0_grip_site")
        apply_fixture_layout(env, layout)
        # demo end-effector path and object onsets (states[t] -> p_t)
        P, objp = [], {o: [] for o in scene.adr}
        for t in range(T):
            sim.set_state_from_flattened(states[t]); sim.forward()
            P.append(sim.data.site_xpos[sid].copy())
            for o in objp:
                objp[o].append(scene.obj_pos(o))
        P = np.array(P)
        src, dst = SRC_DST[tid]
        sp = np.array(objp[src]); dev = np.linalg.norm(sp[:, :2] - sp[0, :2], axis=1)
        mv = np.nonzero(dev > TOUCH)[0]
        if len(mv) == 0:
            open(failp, "w").write("src never moves"); continue
        t_on = int(mv[0])
        grip = acts[:, 6]
        opens = [t for t in range(1, T) if grip[t - 1] > 0 and grip[t] <= 0]
        closes = [t for t in range(1, T) if grip[t - 1] <= 0 and grip[t] > 0]
        t_a = max([t for t in opens if t < t_on - 5], default=0)
        t_rel = min([t for t in opens if t > t_on], default=T - 1)
        rng = np.random.default_rng(zlib.crc32(f"{cond}|{tid}|{demo}|{copy}".encode()))
        # sample shifts at the initial state (collision-free)
        env.reset(); apply_fixture_layout(env, layout)
        env.set_init_state(states[0])
        sim = scene.sim                       # env.reset() rebuilds the MjSim object
        s0 = sim.get_state().flatten().copy()
        shifts = {}
        for o in NEEDED[tid]:
            if R == 0:
                shifts[o] = np.zeros(2); continue
            for k in range(60):
                d = rng.uniform(0, R) * random_dir(rng)
                sim.set_state_from_flattened(s0)
                scene.apply_shifts({**shifts, o: d})
                if not scene.collides(list(shifts) + [o]):
                    shifts[o] = d; break
        if len(shifts) < len(NEEDED[tid]):
            open(failp, "w").write("no collision-free shift"); continue
        ds = np.r_[shifts[src], 0.0]
        dd = np.r_[shifts[dst], 0.0] if dst else np.zeros(3)
        off = np.zeros((T + 1, 3))
        ramp_end = max(t_a + 1, t_on - 5)
        for t in range(T + 1):
            if t <= t_a:
                w = 0.0; off[t] = 0
            elif t < ramp_end:
                off[t] = ds * (t - t_a) / (ramp_end - t_a)
            elif t <= t_on:
                off[t] = ds
            elif t < t_rel:
                off[t] = ds + (dd - ds) * (t - t_on) / max(1, t_rel - t_on)
            else:
                off[t] = dd
        Pt = np.vstack([P, P[-1:]]) + off
        sim.set_state_from_flattened(s0)
        scene.apply_shifts(shifts)
        obs = env.env._get_observations(force_update=True)
        imgs, gts, ex_acts = [], [], []
        success = False
        for t in range(T + 40):
            tt = min(t, T - 1)
            a = acts[tt].copy()
            if t >= T:
                a[:6] = 0
            pn = sim.data.site_xpos[sid].copy()
            a[:3] = np.clip(a[:3] + KP * (Pt[min(t + 1, T)] - pn) / 0.05, -1, 1)
            obs, _, done, _ = env.step(a)
            ex_acts.append(a)
            imgs.append(scene.render()); gts.append(scene.gt_positions())
            if env.check_success():
                success = True; break
        stats.append(dict(task=tid, demo=demo, copy=copy, success=success, T=len(ex_acts), T_orig=T,
                          shift={o: float(np.linalg.norm(v)) for o, v in shifts.items()}))
        if not success:
            open(failp, "w").write(json.dumps(stats[-1]));
            print(f"[w{wid}] {cond} t{tid} d{demo} c{copy} FAIL ({time.time() - t0:.1f}s)", flush=True)
            continue
        imgs = np.stack(imgs[:-1]); gts = np.stack(gts[:-1])     # frames 0..T-2 (last frame dropped as in phase0)
        meta = dict(shifts={o: v.tolist() for o, v in shifts.items()}, t_a=t_a, t_on=t_on, t_rel=t_rel, T_orig=T)
        q.put((op, imgs, gts, json.dumps(meta), np.array(ex_acts, np.float32)))
        if demo % 10 == 0 and copy == 0:
            import imageio
            sd = os.path.join(EXP, "samples", "dinov2", cond); os.makedirs(sd, exist_ok=True)
            imageio.mimsave(os.path.join(sd, f"t{tid}_d{demo}.mp4"), [np.concatenate(list(im), 1) for im in imgs], fps=20)
        print(f"[w{wid}] {cond} t{tid} d{demo} c{copy} OK T={len(ex_acts)}/{T} shift={ {o: round(float(np.linalg.norm(v))*100,1) for o,v in shifts.items()} } ({time.time() - t0:.1f}s)", flush=True)
    if env is not None:
        env.close()
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, default=10.0, help="cm")
    ap.add_argument("--demos", default="0-29")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--tasks", default="1,2,3,4,5,6,8,9")
    a = ap.parse_args()
    cond = f"rt{int(a.R)}"
    demos = list(range(int(a.demos.split("-")[0]), int(a.demos.split("-")[1]) + 1))
    tasks = [int(x) for x in a.tasks.split(",")]
    jobs = [(t, d, c) for t in tasks for d in demos for c in range(a.copies)]
    per = int(np.ceil(len(jobs) / a.workers))
    chunks = [jobs[i * per:(i + 1) * per] for i in range(a.workers)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=64)
    ps = [ctx.Process(target=worker, args=(ch, cond, a.R / 100, 0, i, q)) for i, ch in enumerate(chunks) if ch]
    for p in ps: p.start()
    encoder_loop(q, len(ps), "dinov2")
    for p in ps: p.join()
    print("done", cond, flush=True)


if __name__ == "__main__":
    main()
