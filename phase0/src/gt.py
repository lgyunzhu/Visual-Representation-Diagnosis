"""Ground-truth attribute definitions for LIBERO-Goal (shared scene for all 10 tasks).

Frame alignment (see phase0/README.md, section 1): the stored observation obs[t] was recorded AFTER executing
actions[t] from states[t], so the sim state that produced image t is states[t+1]
(verified: joint_states[t] == qpos(states[t+1]) exactly). GT for frame t is read from states[t+1];
for the last frame we take one simulator step with actions[T-1] from states[T-1].
"""
import numpy as np

MOVABLE = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
SYMMETRIC = {"akita_black_bowl_1", "plate_1"}            # rotation-symmetric -> position only
ARTIC_JOINTS = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",
                "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]
ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
EEF_SITE = "gripper0_grip_site"

# task -> (target entity, kind, ambiguous?, note)
TASK_TARGET = {
    "open_the_middle_drawer_of_the_cabinet": ("wooden_cabinet_1_cabinet_middle", "body", True,
        "articulated target: position of the middle-drawer body (moves when the drawer opens); its joint is also in `articulated`"),
    "put_the_bowl_on_the_stove": ("akita_black_bowl_1", "object", False, ""),
    "put_the_wine_bottle_on_top_of_the_cabinet": ("wine_bottle_1", "object", False, ""),
    "open_the_top_drawer_and_put_the_bowl_inside": ("akita_black_bowl_1", "object", True,
        "two-stage task; the manipulated object of the final goal (bowl) is used; the top drawer is covered by `articulated`"),
    "put_the_bowl_on_top_of_the_cabinet": ("akita_black_bowl_1", "object", False, ""),
    "push_the_plate_to_the_front_of_the_stove": ("plate_1", "object", False, ""),
    "put_the_cream_cheese_in_the_bowl": ("cream_cheese_1", "object", False, ""),
    "turn_on_the_stove": ("flat_stove_1_button", "body", True,
        "articulated target: stove knob body position (essentially static within an episode); the knob angle is in `articulated`"),
    "put_the_bowl_on_the_plate": ("akita_black_bowl_1", "object", False, ""),
    "put_the_wine_bottle_on_the_rack": ("wine_bottle_1", "object", False, ""),
}


def rot6d(mat):
    """First two columns of the rotation matrix, flattened (Zhou et al. 6D)."""
    m = np.asarray(mat).reshape(3, 3)
    return np.concatenate([m[:, 0], m[:, 1]])


def group_layout():
    """Dimension names per group (fixed across tasks)."""
    L = {}
    L["target_obj"] = ["pos_x", "pos_y", "pos_z"] + [f"rot6d_{i}" for i in range(6)]
    oo = []
    for o in MOVABLE:
        oo += [f"{o}_pos_{a}" for a in "xyz"]
        if o not in SYMMETRIC:
            oo += [f"{o}_rot6d_{i}" for i in range(6)]
    L["other_objs"] = oo
    L["gripper"] = ["ee_x", "ee_y", "ee_z"] + [f"ee_rot6d_{i}" for i in range(6)] + ["opening"]
    L["joints"] = ARM_JOINTS
    L["articulated"] = ARTIC_JOINTS
    return L


GROUPS = ["target_obj", "other_objs", "gripper", "joints", "articulated"]


def task_masks(task):
    """Per-task validity mask per group (dims excluded from loss/R2 are False)."""
    L = group_layout()
    tgt, kind, _, _ = TASK_TARGET[task]
    m = {g: np.ones(len(L[g]), bool) for g in GROUPS}
    if kind != "object" or tgt in SYMMETRIC:
        m["target_obj"][3:] = False
    if kind == "object":   # "remaining" objects: mask out the target's own entries
        m["other_objs"] = np.array([not n.startswith(tgt) for n in L["other_objs"]])
    return m


class GTReader:
    """Reads GT attributes from a LIBERO env's MuJoCo sim at its current state."""

    def __init__(self, env):
        e = env.env
        self.env = env
        m = e.sim.model
        # LIBERO's own object->body map (movable bodies are named "<obj>_main")
        self.body_id = {n: e.obj_body_id[n] for n in MOVABLE}
        for n in ["wooden_cabinet_1_cabinet_middle", "flat_stove_1_button"]:
            self.body_id[n] = m.body_name2id(n)
        self.artic_adr = [m.get_joint_qpos_addr(j) for j in ARTIC_JOINTS]
        self.arm_adr = [m.get_joint_qpos_addr(j) for j in ARM_JOINTS]
        self.fing_adr = [m.get_joint_qpos_addr(j) for j in FINGER_JOINTS]
        self.eef_sid = m.site_name2id(EEF_SITE)

    @property
    def sim(self):
        # resolved on every access: env.reset() with hard_reset=True rebuilds the MjSim object
        # (ids are unchanged because the model XML is the same task)
        return self.env.env.sim

    def set_state(self, state):
        self.sim.set_state_from_flattened(state)
        self.sim.forward()

    def pose(self, body):
        d = self.sim.data
        i = self.body_id[body]
        return d.body_xpos[i].copy(), d.body_xmat[i].reshape(3, 3).copy()

    def read(self, task):
        d = self.sim.data
        out = {}
        tgt, kind, _, _ = TASK_TARGET[task]
        p, R = self.pose(tgt)
        rot = rot6d(R) if (kind == "object" and tgt not in SYMMETRIC) else np.zeros(6)
        out["target_obj"] = np.concatenate([p, rot])
        oo = []
        for o in MOVABLE:
            p, R = self.pose(o)
            oo.append(p)
            if o not in SYMMETRIC:
                oo.append(rot6d(R))
        out["other_objs"] = np.concatenate(oo)
        ee_p = d.site_xpos[self.eef_sid].copy()
        ee_R = d.site_xmat[self.eef_sid].reshape(3, 3).copy()
        q = d.qpos
        opening = q[self.fing_adr[0]] - q[self.fing_adr[1]]
        out["gripper"] = np.concatenate([ee_p, rot6d(ee_R), [opening]])
        out["joints"] = q[self.arm_adr].copy()
        out["articulated"] = q[self.artic_adr].copy()
        return out
