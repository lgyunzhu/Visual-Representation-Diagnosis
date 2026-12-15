"""Re-render LIBERO-Goal demos with counterfactual scene edits and cache frozen-encoder features z.

Conditions (--cond):
  orig         features of the ORIGINAL hdf5 images (from the phase0 cache: CLS + patch mean per camera)
  rr           re-render through the current simulator, no edit (the "re-render only" control)
  aug{R}       every UNNEEDED movable object shifted by r~U(0,R cm), random direction (main: aug10; dose: aug2, aug6)
  augcb10      like aug10 but only cheese / wine bottle may be shifted (E3b: bowl/plate are held out)
  wrong10      every NEEDED movable object shifted by r~U(0,10cm); actions kept (E2 negative control)
  app          unneeded objects keep their position but get a random texture/tint (E3a appearance only)
  probe10      demos 30-49: all 4 movable objects shifted by U(0,10cm) (probe / LEACE fitting set)
A shift is applied to an object only on the frames BEFORE the demo first moves it (>3 mm); later frames
show it where the demo has it. Shifts are rejected (resampled up to 30x, else the object is left in
place) if the object would penetrate anything on any applied frame or leave the table.
Output per (task, demo, copy): npz with z [T,4D] fp16, gt [T,15] (4 objects + gripper pos), meta.
"""
import os, sys, json, time, argparse, zlib
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import multiprocessing as mp

EXP = os.path.expandvars("$SCRATCH/phase0/exp1")
FEAT = os.path.join(EXP, "data", "feat")
TOUCH_TOL = 0.003


def out_path(enc, cond, task_id, demo, copy):
    return os.path.join(FEAT, enc, cond, f"t{task_id}_d{demo}_c{copy}.npz")


def parse_cond(cond):
    """-> dict(objs=fn(tid)->list, R=meters or None, appearance=bool)"""
    from src.scene import NEEDED, unneeded, ALL_OBJ
    if cond == "rr":
        return dict(objs=lambda t: [], R=None, app=False)
    if cond == "app":
        return dict(objs=lambda t: unneeded(t), R=None, app=True)
    if cond.startswith("augcb"):
        return dict(objs=lambda t: [o for o in unneeded(t) if o in ("cheese", "bottle")], R=float(cond[5:]) / 100, app=False)
    if cond.startswith("aug"):
        return dict(objs=lambda t: unneeded(t), R=float(cond[3:]) / 100, app=False)
    if cond.startswith("wrong"):
        return dict(objs=lambda t: list(NEEDED[t]), R=float(cond[5:]) / 100, app=False)
    if cond.startswith("probe"):
        return dict(objs=lambda t: list(ALL_OBJ), R=float(cond[5:]) / 100, app=False)
    raise ValueError(cond)


def worker(jobs, cond, enc_name, gpu, wid, sample_dir, q):
    """Renders only (EGL; the GPU is in Exclusive_Process mode so CUDA lives in the main process)."""
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    import h5py
    from src.common import TASKS, make_env, get_suite, hdf5_path, demo_fixture_layout, apply_fixture_layout
    from src.scene import Scene, random_dir
    spec = parse_cond(cond)
    suite = get_suite()
    cur_tid, env, scene = None, None, None
    for (tid, demo, copy) in jobs:
        op = out_path(enc_name, cond, tid, demo, copy)
        if os.path.exists(op):
            continue
        if tid != cur_tid:
            if env is not None:
                env.close()
            env = make_env(tid, suite=suite); env.reset(); scene = Scene(env); cur_tid = tid
        t0 = time.time()
        with h5py.File(hdf5_path(TASKS[tid]), "r") as f:
            g = f["data"][f"demo_{demo}"]
            states = g["states"][:]
            layout = demo_fixture_layout(g.attrs["model_file"])
        apply_fixture_layout(env, layout)
        aligned = states[1:]                       # aligned[t] produced obs[t]; frames 0..T-2
        T = len(aligned)
        sim = scene.sim
        # object trajectories -> first frame each object is moved by the demo
        pos = {o: [] for o in scene.adr}
        for t in range(T):
            sim.set_state_from_flattened(aligned[t])
            for o in pos:
                a = scene.adr[o]; pos[o].append(sim.data.qpos[a:a + 3].copy())
        onset = {}
        for o in pos:
            p = np.array(pos[o]); dev = np.linalg.norm(p[:, :2] - p[0, :2], axis=1)
            mv = np.nonzero(dev > TOUCH_TOL)[0]
            onset[o] = int(mv[0]) if len(mv) else T
        rng = np.random.default_rng(zlib.crc32(f"{cond}|{tid}|{demo}|{copy}".encode()))
        shifts, tries = {}, {}
        for o in spec["objs"](tid):
            if spec["R"] is None or onset[o] == 0:
                continue
            ok = False
            for k in range(30):
                r = rng.uniform(0, spec["R"])
                cand = {**shifts, o: r * random_dir(rng)}
                bad = False
                for t in range(onset[o]):
                    sim.set_state_from_flattened(aligned[t])
                    scene.apply_shifts({q: d for q, d in cand.items() if t < onset[q]})
                    if scene.collides([q for q in cand if t < onset[q]]):
                        bad = True; break
                if not bad:
                    shifts, ok = cand, True; break
            tries[o] = dict(ok=ok, tries=k + 1)
        if spec["app"]:
            scene.set_appearance(spec["objs"](tid), rng)
        imgs, gts = [], []
        for t in range(T):
            sim.set_state_from_flattened(aligned[t])
            scene.apply_shifts({q: d for q, d in shifts.items() if t < onset[q]})
            imgs.append(scene.render()); gts.append(scene.gt_positions())
        if spec["app"]:
            scene.reset_appearance()
        imgs = np.stack(imgs)                                   # [T, 2, H, W, 3]
        meta = dict(shifts={o: d.tolist() for o, d in shifts.items()}, onset=onset, tries=tries,
                    applied_frac={o: onset[o] / T for o in shifts})
        q.put((op, imgs, np.stack(gts), json.dumps(meta)))
        if sample_dir and demo % 10 == 0 and copy == 0:
            import imageio
            os.makedirs(sample_dir, exist_ok=True)
            fr = [0, T // 2]
            imageio.imwrite(os.path.join(sample_dir, f"t{tid}_d{demo}.png"),
                            np.concatenate([np.concatenate(list(imgs[t]), 1) for t in fr], 0))
        print(f"[w{wid}] {cond} t{tid} d{demo} c{copy} T={T} shifts={ {o: round(float(np.linalg.norm(d))*100, 1) for o, d in shifts.items()} } {time.time() - t0:.1f}s", flush=True)
    if env is not None:
        env.close()
    q.put(None)


def encoder_loop(q, n_workers, enc_name):
    import torch
    from src.encoders import build_encoder, encode_images
    from src.scene import z_from_encoder_out
    enc = build_encoder(enc_name)
    done = 0
    while done < n_workers:
        item = q.get()
        if item is None:
            done += 1; continue
        op, imgs, gts, meta = item[:4]
        extra = dict(act=item[4]) if len(item) > 4 else {}
        out = encode_images(enc, imgs.reshape(-1, *imgs.shape[2:]))
        z = z_from_encoder_out(out["grid"], out["glob"]).cpu().numpy().astype(np.float16)
        os.makedirs(os.path.dirname(op), exist_ok=True)
        np.savez(op + ".tmp.npz", z=z, gt=gts, meta=meta, **extra)
        os.replace(op + ".tmp.npz", op)


def orig_from_phase0(enc_name, demos):
    """z for the original hdf5 images from the phase0 feature cache (identical encoder path)."""
    from src.common import TASKS, FEAT_DIR, CAMERAS
    for tid in range(10):
        for d in demos:
            op = out_path(enc_name, "orig", tid, d, 0)
            if os.path.exists(op):
                continue
            zz = np.load(os.path.join(FEAT_DIR, enc_name, f"{TASKS[tid]}_{d}.npz"))
            parts = []
            for c in CAMERAS:
                parts += [zz[f"{c}_glob"].astype(np.float32), zz[f"{c}_grid"].astype(np.float32).mean(1)]
            z = np.concatenate(parts, 1).astype(np.float16)
            os.makedirs(os.path.dirname(op), exist_ok=True)
            np.savez(op, z=z, gt=np.zeros((len(z), 15), np.float32), meta="{}")
    print("orig done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--enc", default="dinov2")
    ap.add_argument("--demos", default="0-29")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    rng_ = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(x) for x in s.split(",")]
    demos, tasks = rng_(a.demos), rng_(a.tasks)
    if a.cond == "orig":
        return orig_from_phase0(a.enc, demos)
    jobs = [(t, d, c) for t in tasks for d in demos for c in range(a.copies)]
    jobs = [j for j in jobs if not os.path.exists(out_path(a.enc, a.cond, *j))]
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    # contiguous chunks so that each worker mostly stays on one task (env rebuild is ~10 s)
    n = a.workers
    per = int(np.ceil(len(jobs) / n)) if jobs else 0
    chunks = [jobs[i * per:(i + 1) * per] for i in range(n)]
    ctx = mp.get_context("spawn")
    sample_dir = os.path.join(EXP, "samples", a.enc, a.cond)
    q = ctx.Queue(maxsize=64)
    ps = [ctx.Process(target=worker, args=(ch, a.cond, a.enc, a.gpu, i, sample_dir, q)) for i, ch in enumerate(chunks) if ch]
    t0 = time.time()
    for p in ps: p.start()
    encoder_loop(q, len(ps), a.enc)
    for p in ps: p.join()
    bad = [p.exitcode for p in ps if p.exitcode != 0]
    print(f"done {a.cond} in {time.time() - t0:.0f}s; failed workers: {bad}", flush=True)


if __name__ == "__main__":
    main()
