"""Step 4: cache frozen-encoder tokens for every valid frame (0..T-2, see src/gt.py) of every demo
in the policy pools (0-29) and probe pools (30-49), both cameras.

Output: $P0/data/derived/features/<enc>/<task>_<demo>.npz with fp16 arrays
  agentview_grid [T,64,D], agentview_glob [T,D], eye_in_hand_grid [T,64,D], eye_in_hand_glob [T,D]
Images go through common.orient -> encoders.encode_images (the same path the rollout uses).

  python scripts/cache_features.py --enc dinov2 [--demos 0-49] [--device cuda]
  python scripts/cache_features.py --enc dinov2 --validate      # check 1 (cached vs online)
"""
import os, sys, time, argparse, json
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
import h5py
import torch
from src.common import TASKS, hdf5_path, orient, FEAT_DIR, DATA_OBS_KEYS, CAMERAS, save_json, seed_all, OUT
from src.encoders import build_encoder, encode_images, ENCODER_SOURCES

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def parse_range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def cache(enc_name, demos, device, threads, tasks=None):
    if device == "cpu":
        torch.set_num_threads(threads)
    seed_all(0)
    enc = build_encoder(enc_name, device=device)
    od = os.path.join(FEAT_DIR, enc.name); os.makedirs(od, exist_ok=True)
    if not os.path.exists(os.path.join(od, "config.json")):
      save_json(dict(encoder=enc.name, source=ENCODER_SOURCES[enc_name.replace("_rand", "")], random_init=enc_name.endswith("_rand"),
                   init_seed=0, dim=enc.dim, demos=demos, device=device, dtype="float16", frames="0..T-2 (last frame dropped)",
                   orient="vertical flip (common.orient)", resize="bicubic 128->224, align_corners=False, clamp [0,1]"),
              os.path.join(od, "config.json"))
    t0 = time.time(); n = 0
    for task in (TASKS if tasks is None else [TASKS[i] for i in tasks]):
        with h5py.File(hdf5_path(task), "r") as f:
            for di in demos:
                p = os.path.join(od, f"{task}_{di}.npz")
                if os.path.exists(p):
                    continue
                g = f["data"][f"demo_{di}"]
                Tv = g["actions"].shape[0] - 1
                out = {}
                for cam in CAMERAS:
                    imgs = orient(g["obs"][DATA_OBS_KEYS[cam]][:Tv])
                    o = encode_images(enc, imgs, batch_size=128)
                    out[f"{cam}_grid"] = o["grid"].cpu().numpy().astype(np.float16)
                    out[f"{cam}_glob"] = o["glob"].cpu().numpy().astype(np.float16)
                np.savez(p + ".tmp.npz", **out); os.replace(p + ".tmp.npz", p)
                n += Tv
        print(f"[{enc.name}] {task} done, {n} frames, {time.time() - t0:.0f}s", flush=True)
    print("total", n, "frames", time.time() - t0, "s")


def validate(enc_name, device, n_frames=50, seed=0):
    """Check 1: cached features vs a fresh online forward pass of the same frames through the exact
    rollout path (raw OpenGL-convention image -> orient -> encode_images, batch of 1 like a single env)."""
    from src.rollout import encode_obs_batch  # the function the rollout loop calls
    rng = np.random.default_rng(seed)
    enc = build_encoder(enc_name, device=device)
    od = os.path.join(FEAT_DIR, enc.name)
    files = sorted(fn for fn in os.listdir(od) if fn.endswith(".npz"))
    res = []
    for k in range(n_frames):
        fn = files[rng.integers(len(files))]
        task, di = fn[:-4].rsplit("_", 1)
        z = np.load(os.path.join(od, fn))
        t = int(rng.integers(z["agentview_grid"].shape[0]))
        with h5py.File(hdf5_path(task), "r") as f:
            raw = {cam: f["data"][f"demo_{di}"]["obs"][DATA_OBS_KEYS[cam]][t] for cam in CAMERAS}
        env_obs = [{"agentview_image": raw["agentview"], "robot0_eye_in_hand_image": raw["eye_in_hand"]}]
        tok = encode_obs_batch(enc, env_obs)          # dict(grid [1,2,64,D], glob [1,2,D]) fp32
        for ci, cam in enumerate(CAMERAS):
            for kind in ["grid", "glob"]:
                c = z[f"{cam}_{kind}"][t].astype(np.float32)
                o = tok[kind][0, ci].cpu().numpy()
                o16 = o.astype(np.float16).astype(np.float32)
                res.append(dict(file=fn, t=t, cam=cam, kind=kind, max_abs=float(np.abs(c - o).max()),
                                max_abs_after_fp16=float(np.abs(c - o16).max()),
                                max_rel=float((np.abs(c - o) / (np.abs(o) + 1e-3)).max()),
                                scale=float(np.abs(o).max())))
    max_abs = max(r["max_abs"] for r in res)
    max_rel = max(r["max_rel"] for r in res)
    # fp16 has a 10-bit mantissa: rounding error <= 2^-11 relative (~4.9e-4); allow 2x for device/batch effects
    tol_ok = all(r["max_abs"] <= 2 * (2 ** -11) * r["scale"] + 1e-3 for r in res)
    summary = dict(encoder=enc.name, n_frames=n_frames, max_abs_diff=max_abs, max_rel_diff=max_rel,
                   max_abs_diff_after_rounding_online_to_fp16=max(r["max_abs_after_fp16"] for r in res),
                   max_feature_scale=max(r["scale"] for r in res), passed=bool(tol_ok), device=device)
    od2 = os.path.join(OUT, "check1_cache_vs_online"); os.makedirs(od2, exist_ok=True)
    save_json(dict(summary=summary, per_frame=res), os.path.join(od2, f"{enc.name}.json"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True)
    ap.add_argument("--demos", default="0-49")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--tasks", default=None, help="e.g. 0-4 (default all)")
    a = ap.parse_args()
    if a.validate:
        validate(a.enc, a.device)
    else:
        cache(a.enc, parse_range(a.demos), a.device, a.threads, parse_range(a.tasks) if a.tasks else None)
