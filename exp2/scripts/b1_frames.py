"""Stage B precheck, B1: randomized-displacement frames (never used for policy training).

  python scripts/b1_frames.py --task 1 --n 2000            # render -> $ROOT/b1/frames_task1.npz (CPU, OSMesa)
  python scripts/b1_frames.py --encode                      # DINOv2 (Phase 0 wrapper) -> $ROOT/b1/feat_task*.npz (GPU)
  python scripts/b1_frames.py --encode_demos                # DINOv2 features of demos 45-49 are taken from the Phase 0 cache

Each frame: a random demo d in 30-49 and a random frame t of it (sim state states[t+1], the demo's own fixture layout);
then every movable object that touches neither the gripper nor another movable object is displaced by a vector drawn
uniformly over the 10 cm disk (kinematic edit, no physics), resampled up to 20 times until it passes the Step 4
penetration / table / footprint checks (else it stays). Rendering = Phase 0 path: 128 x 128 agentview + eye-in-hand,
vertical flip (orient), bicubic 128 -> 224 inside the encoder wrapper, DINOv2 CLS + 8x8 pooled patch grid.
Ground truth (robot base frame): rel [7,3] of all objects, grip_open, ee_rot6d, plus demo/frame/displacements.
Split by scene source: demos 30-44 train, 45-49 validation (no source demo is in both).
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.expandvars("$REPO/exp2"))
import numpy as np
import h5py
from src.common import (TASKS, MOVE_TASKS, MOVABLE, OBJ_NAMES, ROOT, hdf5_path, make_env, get_suite, StateReader,
                        demo_fixture_layout, apply_fixture_layout, p0common, save_json)
from src.displace import Displacer

B1_DIR = os.path.join(ROOT, "b1")
FINGER_BODIES = ("gripper0_leftfinger", "gripper0_rightfinger", "gripper0_finger_joint1_tip", "gripper0_finger_joint2_tip")


def touching(dp, o, others_geoms):
    d = dp.sim.data
    mine = set(dp.coll[o])
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > 0.001:
            continue
        if (c.geom1 in mine and c.geom2 in others_geoms) or (c.geom2 in mine and c.geom1 in others_geoms):
            return True
    return False


def render_task(tid, n, seed=0):
    rng = np.random.default_rng(10_000 + tid + seed)
    suite = get_suite()
    env = make_env(tid, res=128, suite=suite, use_camera_obs=True)
    env.seed(0); env.reset()
    env.env.hard_reset = False
    dp = Displacer(env); rd = StateReader(env)
    m = env.env.sim.model
    finger_geoms = set(g for g in range(m.ngeom) if m.body_id2name(m.geom_bodyid[g]).startswith("gripper0"))
    f = h5py.File(hdf5_path(TASKS[tid]), "r")
    demos = {}
    imgs, out = [], dict(rel=[], grip_open=[], ee_rot6d=[], demo=[], frame=[], disp=[], moved=[], obj_pos=[])
    img_check = []
    t0 = time.time()
    for k in range(n):
        d = int(rng.integers(30, 50))
        if d not in demos:
            g = f["data"][f"demo_{d}"]
            demos[d] = (g["states"][:], demo_fixture_layout(g.attrs["model_file"]))
        states, layout = demos[d]
        t = int(rng.integers(0, len(states) - 1))
        apply_fixture_layout(env, layout)
        env.env.sim.set_state_from_flattened(states[t + 1]); env.env.sim.forward()
        if k < 5:      # rendering check vs the stored demo image (no displacement)
            obs = env.env._get_observations(force_update=True)
            g = f["data"][f"demo_{d}"]
            img_check.append(float(np.abs(obs["agentview_image"].astype(float) - g["obs/agentview_rgb"][t]).mean()))
        disp = np.zeros((len(MOVABLE), 2)); moved = np.zeros(len(MOVABLE), bool)
        mov_geoms = {o: set(dp.coll[o]) for o in MOVABLE}
        for j, o in enumerate(MOVABLE):
            others = finger_geoms | set().union(*[mov_geoms[q] for q in MOVABLE if q != o])
            if touching(dp, o, others):
                continue
            a = dp.qadr[o]
            q0 = env.env.sim.data.qpos[a:a + 2].copy()
            for _ in range(20):
                r = 0.10 * np.sqrt(rng.uniform()); ang = rng.uniform(0, 2 * np.pi)
                dv = r * np.array([np.cos(ang), np.sin(ang)])
                ok, why, _ = dp.apply(o, dv, settle=False)
                if ok:
                    disp[j] = dv; moved[j] = True
                    break
                env.env.sim.data.qpos[a:a + 2] = q0; env.env.sim.forward()
        obs = env.env._get_observations(force_update=True)
        imgs.append(np.stack([p0common.orient(obs["agentview_image"]), p0common.orient(obs["robot0_eye_in_hand_image"])]))
        r = rd.read()
        out["rel"].append(r["rel"]); out["grip_open"].append(r["grip_open"]); out["ee_rot6d"].append(r["ee_rot6d"])
        out["obj_pos"].append(r["obj_pos"]); out["demo"].append(d); out["frame"].append(t)
        out["disp"].append(disp); out["moved"].append(moved)
        if (k + 1) % 200 == 0:
            print(f"task {tid}: {k + 1}/{n} frames, {time.time() - t0:.0f}s, moved frac {np.mean(out['moved']):.2f}", flush=True)
    os.makedirs(B1_DIR, exist_ok=True)
    np.savez(os.path.join(B1_DIR, f"frames_task{tid}.npz"), imgs=np.stack(imgs).astype(np.uint8),
             **{k: np.array(v) for k, v in out.items()})
    save_json(dict(task=tid, n=n, seed=seed, render_check_mean_abs_px=img_check, moved_frac=float(np.mean(out["moved"])),
                   time_s=time.time() - t0), os.path.join(B1_DIR, f"frames_task{tid}.json"))
    print("render check (mean abs px diff vs stored demo image, undisplaced):", img_check)


def load_p0_encoders():
    import importlib.util as ilu
    spec = ilu.spec_from_file_location("p0encoders", os.path.expandvars("$REPO/phase0/src/encoders.py"))
    mod = ilu.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def encode():
    import torch
    E = load_p0_encoders()
    enc = E.build_encoder("dinov2")
    for tid in MOVE_TASKS:
        z = np.load(os.path.join(B1_DIR, f"frames_task{tid}.npz"))
        imgs = z["imgs"]                         # [N,2,128,128,3] oriented
        N = len(imgs)
        with torch.no_grad():
            o = E.encode_images(enc, imgs.reshape(N * 2, 128, 128, 3), batch_size=256)
        grid = o["grid"].view(N, 2, 64, -1).half().cpu().numpy()
        glob = o["glob"].view(N, 2, -1).half().cpu().numpy()
        np.savez(os.path.join(B1_DIR, f"feat_task{tid}.npz"), grid=grid, glob=glob)
        print("encoded task", tid, grid.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--encode", action="store_true")
    a = ap.parse_args()
    if a.encode:
        encode()
    else:
        render_task(a.task, a.n)
