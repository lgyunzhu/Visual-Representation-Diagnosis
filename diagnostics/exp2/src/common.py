"""Activation experiment: shared paths, object order, task roles, state reader.

Everything is in the ROBOT BASE frame (base body is axis-aligned in LIBERO-Goal, quat = identity; we
still subtract the live base position and rotate by the live base rotation), in meters.
"""
import os, sys, json
import numpy as np

import importlib.util as _ilu
# Phase 0's package is also called `src`; load its common.py by path (read-only reuse) as `p0common`.
_spec = _ilu.spec_from_file_location("p0common", os.path.expandvars("$REPO/phase0/src/common.py"))
p0common = _ilu.module_from_spec(_spec); _spec.loader.exec_module(p0common)
TASKS, N_TASKS, hdf5_path, make_env, get_suite = (p0common.TASKS, p0common.N_TASKS, p0common.hdf5_path,
                                                  p0common.make_env, p0common.get_suite)
demo_fixture_layout, apply_fixture_layout = p0common.demo_fixture_layout, p0common.apply_fixture_layout
seed_all, save_json, load_json = p0common.seed_all, p0common.save_json, p0common.load_json

SCRATCH = os.environ["SCRATCH"]
ROOT = os.path.join(SCRATCH, "phase0", "activation")
STATE_DIR = os.path.join(ROOT, "state")
CKPT_DIR = os.path.join(ROOT, "ckpt")
EVAL_DIR = os.path.join(ROOT, "eval")
LOG_DIR = os.path.join(ROOT, "logs")
CODE = os.path.expandvars("$REPO/exp2")
REPORTS = os.path.join(CODE, "reports")
CONFIGS = os.path.join(CODE, "configs")

# Fixed global object order (task independent).
OBJ_NAMES = ["bowl", "plate", "cream_cheese", "wine_bottle", "cabinet", "stove", "wine_rack"]
OBJ_BODY = {"bowl": "akita_black_bowl_1_main", "plate": "plate_1_main", "cream_cheese": "cream_cheese_1_main",
            "wine_bottle": "wine_bottle_1_main", "cabinet": "wooden_cabinet_1_main",
            "stove": "flat_stove_1_main", "wine_rack": "wine_rack_1_main"}
MOVABLE = ["bowl", "plate", "cream_cheese", "wine_bottle"]
ARTIC_JOINTS = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",
                "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]
ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
EEF_SITE = "gripper0_grip_site"

# Task roles (0-based task id; report numbering = id + 1). Verified against the BDDL goal predicates
# by scripts/task_roles.py, which writes configs/task_roles.json.
#   picked: the movable object that the robot manipulates;  goal: the place/object it goes to.
ROLES = {
    0: dict(picked=None, goal="cabinet", needed=["cabinet"]),
    1: dict(picked="bowl", goal="stove", needed=["bowl", "stove"]),
    2: dict(picked="wine_bottle", goal="cabinet", needed=["wine_bottle", "cabinet"]),
    3: dict(picked="bowl", goal="cabinet", needed=["bowl", "cabinet"]),
    4: dict(picked="bowl", goal="cabinet", needed=["bowl", "cabinet"]),
    5: dict(picked="plate", goal="stove", needed=["plate", "stove"]),
    6: dict(picked="cream_cheese", goal="bowl", needed=["cream_cheese", "bowl"]),
    7: dict(picked=None, goal="stove", needed=["stove"]),
    8: dict(picked="bowl", goal="plate", needed=["bowl", "plate"]),
    9: dict(picked="wine_bottle", goal="wine_rack", needed=["wine_bottle", "wine_rack"]),
}
MOVE_TASKS = [1, 2, 4, 5, 6, 8, 9]          # report tasks #2,#3,#5,#6,#7,#9,#10


def unneeded_obj(tid):
    """First movable object (global order) that is not in the task goal."""
    return [o for o in MOVABLE if o not in ROLES[tid]["needed"]][0]


def rot6d(mat):
    m = np.asarray(mat).reshape(3, 3)
    return np.concatenate([m[:, 0], m[:, 1]])


# Layout of the raw state vector stored per frame (all arms are column subsets of it).
RAW_LAYOUT = (["joints"] * 7 + ["ee_pos"] * 3 + ["ee_rot6d"] * 6 + ["grip_open"] + ["artic"] * 4
              + [f"rel_{o}" for o in OBJ_NAMES for _ in range(3)])
RAW_NAMES = (ARM_JOINTS + ["ee_x", "ee_y", "ee_z"] + [f"ee_rot6d_{i}" for i in range(6)] + ["grip_open"]
             + ARTIC_JOINTS + [f"rel_{o}_{a}" for o in OBJ_NAMES for a in "xyz"])
RAW_DIM = len(RAW_LAYOUT)          # 42


def raw_slice(group):
    idx = [i for i, g in enumerate(RAW_LAYOUT) if g == group]
    return slice(idx[0], idx[-1] + 1)


class StateReader:
    """Reads the activation-experiment state from a LIBERO env's MuJoCo sim at its current state."""

    def __init__(self, env):
        self.env = env
        m = env.env.sim.model
        self.bid = {o: m.body_name2id(OBJ_BODY[o]) for o in OBJ_NAMES}
        self.base_bid = m.body_name2id("robot0_base")
        self.artic_adr = [m.get_joint_qpos_addr(j) for j in ARTIC_JOINTS]
        self.arm_adr = [m.get_joint_qpos_addr(j) for j in ARM_JOINTS]
        self.fing_adr = [m.get_joint_qpos_addr(j) for j in FINGER_JOINTS]
        self.eef_sid = m.site_name2id(EEF_SITE)

    @property
    def sim(self):
        return self.env.env.sim

    def read(self):
        """-> dict with obj_pos [7,3], ee_pos, ee_rot6d, grip_open, joints, artic (base frame), and raw [42]."""
        d = self.sim.data
        bp = d.body_xpos[self.base_bid].copy()
        bR = d.body_xmat[self.base_bid].reshape(3, 3).copy()
        to_base = lambda p: bR.T @ (p - bp)
        obj = np.stack([to_base(d.body_xpos[self.bid[o]]) for o in OBJ_NAMES])
        ee = to_base(d.site_xpos[self.eef_sid])
        eeR = bR.T @ d.site_xmat[self.eef_sid].reshape(3, 3)
        q = d.qpos
        out = dict(obj_pos=obj, ee_pos=ee, ee_rot6d=rot6d(eeR),
                   grip_open=np.array([q[self.fing_adr[0]] - q[self.fing_adr[1]]]),
                   joints=q[self.arm_adr].copy(), artic=q[self.artic_adr].copy())
        out["rel"] = obj - ee[None]
        out["raw"] = np.concatenate([out["joints"], ee, out["ee_rot6d"], out["grip_open"], out["artic"],
                                     out["rel"].reshape(-1)]).astype(np.float64)
        return out
