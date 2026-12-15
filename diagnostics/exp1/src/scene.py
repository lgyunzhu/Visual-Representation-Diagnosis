"""Scene manipulation for counterfactual re-rendering and displaced-object evaluation (LIBERO-Goal).

All edits are KINEMATIC: we write object poses into the sim state and call mj_forward (no physics
step), then render. A shift is accepted only if, at every frame it is applied to, the shifted object
does not penetrate anything (robot, fixtures, other objects) and stays on the table. Because the robot
trajectory is unchanged, this guarantees that the original actions are still physically consistent
with the edited scene (the robot never passes through the moved object).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
from src.common import TASKS, CAMERAS, ENV_OBS_KEYS, orient  # noqa: E402
from src.gt import MOVABLE  # noqa: E402

SHORT = {"akita_black_bowl_1": "bowl", "cream_cheese_1": "cheese", "wine_bottle_1": "bottle", "plate_1": "plate"}
LONG = {v: k for k, v in SHORT.items()}
# Which MOVABLE objects each task needs (Table 3 of the experiment design; goal predicates of the BDDL).
NEEDED = {0: [], 1: ["bowl"], 2: ["bottle"], 3: ["bowl"], 4: ["bowl"], 5: ["plate"],
          6: ["cheese", "bowl"], 7: [], 8: ["bowl", "plate"], 9: ["bottle"]}
ALL_OBJ = ["bowl", "cheese", "bottle", "plate"]


def unneeded(tid):
    return [o for o in ALL_OBJ if o not in NEEDED[tid]]


TABLE_HALF = np.array([0.5, 0.6])     # table_collision geom half-size (x, y), centred at the origin
TABLE_MARGIN = 0.06
PEN_TOL = 0.002                        # m: penetration deeper than this counts as a collision


class Scene:
    def __init__(self, env):
        self.env = env
        e = env.env
        m = e.sim.model
        self.adr, self.geoms, self.vis_geoms = {}, {}, {}
        for o in ALL_OBJ:
            bid = e.obj_body_id[LONG[o]]
            j = [k for k in range(m.njnt) if m.jnt_bodyid[k] == bid][0]
            self.adr[o] = m.jnt_qposadr[j]
            sub = {bid} | {b for b in range(m.nbody) if m.body_parentid[b] == bid}
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub]
            self.geoms[o] = set(g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g])
            self.vis_geoms[o] = [g for g in gs if m.geom_group[g] == 1]
        self.table_geom = m.geom_name2id("table_collision")
        self.orig_matid = m.geom_matid.copy()
        self.orig_rgba = m.geom_rgba.copy()
        # candidate materials for appearance swaps: every material that has a texture
        self.textured_mats = [i for i in range(m.nmat) if m.mat_texid[i] >= 0]

    @property
    def sim(self):
        return self.env.env.sim

    def obj_pos(self, o):
        a = self.adr[o]
        return self.sim.data.qpos[a:a + 3].copy()

    def apply_shifts(self, shifts):
        """shifts: {obj: np.array([dx, dy])} added to the current qpos; then mj_forward."""
        q = self.sim.data.qpos
        for o, d in shifts.items():
            a = self.adr[o]
            q[a] += d[0]; q[a + 1] += d[1]
        self.sim.forward()

    def collides(self, objs):
        """True if any object in objs penetrates something other than the table, or left the table."""
        d = self.sim.data
        for o in objs:
            p = self.obj_pos(o)
            if np.any(np.abs(p[:2]) > TABLE_HALF - TABLE_MARGIN):
                return True
        moved = {g: o for o in objs for g in self.geoms[o]}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 not in moved and g2 not in moved:
                continue
            if c.dist > -PEN_TOL:
                continue
            if g1 == self.table_geom or g2 == self.table_geom:
                continue
            o1, o2 = moved.get(g1), moved.get(g2)
            if o1 is not None and o1 == o2:
                continue          # two geoms of the same object
            return True
        return False

    # ------------------------------------------------------------------ appearance (E3a)
    def set_appearance(self, objs, rng):
        """Give every visual geom of each object in objs a random textured material + random tint."""
        m = self.sim.model
        for o in objs:
            mat = int(rng.choice(self.textured_mats))
            tint = np.concatenate([rng.uniform(0.2, 1.0, 3), [1.0]])
            for g in self.vis_geoms[o]:
                m.geom_matid[g] = mat
                m.geom_rgba[g] = tint

    def reset_appearance(self):
        m = self.sim.model
        m.geom_matid[:] = self.orig_matid
        m.geom_rgba[:] = self.orig_rgba

    # ------------------------------------------------------------------ rendering
    def render(self):
        """Current sim state -> oriented uint8 images [2, H, W, 3] (agentview, eye_in_hand)."""
        obs = self.env.env._get_observations(force_update=True)
        return np.stack([orient(obs[ENV_OBS_KEYS[c]]) for c in CAMERAS])

    def gt_positions(self):
        """Positions of the 4 movable objects (12) + gripper site (3) in the world frame."""
        e = self.env.env
        out = [self.obj_pos(o) for o in ALL_OBJ]
        sid = self.sim.model.site_name2id("gripper0_grip_site")
        out.append(self.sim.data.site_xpos[sid].copy())
        return np.concatenate(out).astype(np.float32)


def random_dir(rng):
    a = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(a), np.sin(a)])


def z_from_encoder_out(grid, glob, n_cam=2):
    """grid [N*2, 64, D], glob [N*2, D] (torch) -> z [N, 2*2*D]: per camera [CLS/global, mean patch]."""
    import torch
    D = glob.shape[-1]
    z = torch.cat([glob, grid.mean(1)], -1)          # [N*2, 2D]
    return z.view(-1, n_cam * 2 * D)
