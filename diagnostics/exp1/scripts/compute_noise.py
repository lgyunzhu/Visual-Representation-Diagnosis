"""E1: per-dimension std (raw feature units) of dz = z(aug10 copy) - z(rr), same frame, over all copy frames
of all policy demos (0-29) and both copies. Also reports how large dz is relative to the frame-to-frame
variation of z, and the fraction of frames where an object was shifted."""
import os, sys, json
sys.path.insert(0, os.path.expandvars("$REPO/exp1")); sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
from src.zpolicy import FEAT, OUTD
cond = sys.argv[1] if len(sys.argv) > 1 else "aug10"
dz, zall = [], []
for t in range(10):
    for d in range(30):
        r = np.load(os.path.join(FEAT, "dinov2", "rr", f"t{t}_d{d}_c0.npz"))["z"].astype(np.float32)
        zall.append(r)
        for c in (0, 1):
            a = np.load(os.path.join(FEAT, "dinov2", cond, f"t{t}_d{d}_c{c}.npz"))["z"].astype(np.float32)
            dz.append(a - r)
dz = np.concatenate(dz); zall = np.concatenate(zall)
std = dz.std(0)
od = os.path.join(OUTD, "noise"); os.makedirs(od, exist_ok=True)
np.save(os.path.join(od, f"{cond}_dz_std.npy"), std)
rep = dict(frames=len(dz), frac_frames_changed=float((np.abs(dz).max(1) > 1e-2).mean()),
           mean_norm_dz=float(np.linalg.norm(dz, axis=1).mean()),
           mean_norm_z_dev=float(np.linalg.norm(zall - zall.mean(0), axis=1).mean()),
           ratio_dzstd_to_zstd_median=float(np.median(std / zall.std(0))))
json.dump(rep, open(os.path.join(od, f"{cond}_dz_report.json"), "w"), indent=1); print(rep)
