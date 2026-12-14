"""Shared paths, task list, image orientation, and env construction for Phase 0."""
import os
import json
import random

import numpy as np

SCRATCH = os.environ["SCRATCH"]
P0 = os.environ.get("P0", os.path.join(SCRATCH, "phase0"))
CODE = os.environ.get("P0_CODE", os.path.expandvars("$REPO/phase0"))
RAW = os.path.join(P0, "data", "raw", "libero_goal")
DERIVED = os.path.join(P0, "data", "derived")
GT_DIR = os.path.join(DERIVED, "gt_state")
FEAT_DIR = os.path.join(DERIVED, "features")
OUT = os.path.join(P0, "outputs")
LOGS = os.path.join(P0, "logs")
REPORTS = os.path.join(CODE, "reports")
CONFIGS = os.path.join(CODE, "configs")

# Task order == libero benchmark order for libero_goal (verified in Step 1/2).
TASKS = [
    "open_the_middle_drawer_of_the_cabinet",
    "put_the_bowl_on_the_stove",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "put_the_bowl_on_top_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
]
N_TASKS = len(TASKS)

# Demo splits (original hdf5 demo indices demo_<i>)
def policy_demos(seed, n_per_task=10):
    """Seed k uses demos n*k ... n*k+n-1 (n=10 by default; n=20 variant only for seed 0)."""
    return list(range(n_per_task * seed, n_per_task * seed + n_per_task))

PROBE_TRAIN = list(range(30, 45))
PROBE_VAL = list(range(45, 50))
CAMERAS = ["agentview", "eye_in_hand"]


def hdf5_path(task):
    return os.path.join(RAW, f"{task}_demo.hdf5")


# ---------------------------------------------------------------------------
# Image orientation. Decided in Step 2 (see phase0/README.md, section 1):
# both the stored hdf5 images and the online env observations follow the OpenGL
# convention (origin bottom-left), i.e. they are upside down. robosuite's own fix
# (macros.IMAGE_CONVENTION="opencv") is a VERTICAL flip only (img[::-1]); a 180-deg
# rotation (used by some LIBERO codebases) would additionally mirror left/right.
# We use the physically correct vertical flip. The SAME function is applied to
# dataset frames and to online env frames.
# ---------------------------------------------------------------------------
def orient(img):
    """img: uint8 [..., H, W, 3] in the stored/online (OpenGL) convention -> upright."""
    return np.ascontiguousarray(img[..., ::-1, :, :])


ENV_OBS_KEYS = {"agentview": "agentview_image", "eye_in_hand": "robot0_eye_in_hand_image"}
DATA_OBS_KEYS = {"agentview": "agentview_rgb", "eye_in_hand": "eye_in_hand_rgb"}


def get_suite():
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()["libero_goal"]()


def make_env(task_id, res=128, seed=0, suite=None, use_camera_obs=True):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = suite or get_suite()
    t = suite.get_task(task_id)
    assert t.name == TASKS[task_id], (t.name, TASKS[task_id])
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res,
                             use_camera_obs=use_camera_obs)
    env.seed(seed)
    return env


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def demo_fixture_layout(model_xml):
    """Fixture placements are randomised per episode inside the MJCF (not in the state vector).
    Parse the root-body pose of every fixture ("<fixture>_main") from a demo's stored model_file."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(model_xml)
    out = {}
    for b in root.iter("body"):
        n = b.get("name", "")
        if n.endswith("_main") and n[:-5] in ("wooden_cabinet_1", "flat_stove_1", "wine_rack_1"):
            pos = np.array([float(x) for x in b.get("pos", "0 0 0").split()])
            quat = np.array([float(x) for x in b.get("quat", "1 0 0 0").split()])
            out[n] = (pos, quat)
    return out


def apply_fixture_layout(env, layout):
    """Write fixture root-body poses into the live MuJoCo model (call before set_state)."""
    sim = env.env.sim
    for n, (pos, quat) in layout.items():
        i = sim.model.body_name2id(n)
        sim.model.body_pos[i] = pos
        sim.model.body_quat[i] = quat
    sim.forward()
