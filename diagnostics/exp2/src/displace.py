"""Step 4: object displacement at the start of an episode (LIBERO-Goal).

Episode start protocol (identical for every arm and condition):
  env.seed(1000*task + init); env.reset(); env.set_init_state(init_states[init]); 5 zero-action steps
  (LIBERO's own settling, as in the teammates' evaluation)
  -> if a displacement is requested: displace() below (which itself runs 10 zero-action settle steps).

displace(): set the object's free-joint x, y to (x0 + dx, y0 + dy) (z and orientation unchanged),
mj_forward, then reject the direction if
  (a) any collision geom of the moved object penetrates (> 2 mm) a geom of another body (table excluded),
      or the object leaves the table (6 cm margin);
  (c) its center lies inside (or within 1 cm of) the table-plane projection of the oriented bounding box of any
      collision geom of another object/fixture (see README, sections 2.4 and 7);
  then run 10 zero-action env steps and reject if
  (b) the object moved > 2 mm (xy) from the displaced position or its height changed by > 5 mm.
Rejected -> restore the pre-displacement state and resample the direction (angle ~ U[0, 2pi)), up to 20
times; then the (task, init, condition) is infeasible for ALL arms.
Directions come from an RNG seeded only by (task, init, condition), never by the arm/policy, and the
accepted plan is saved and re-applied in every evaluation (paired design).
"""
import zlib
import numpy as np

from .common import OBJ_BODY, OBJ_NAMES

PEN_TOL = 0.002
TABLE_HALF = np.array([0.5, 0.6])      # table_collision half-size (x, y), world frame, centered at origin (Phase 1 scene.py)
TABLE_MARGIN = 0.06
FOOT_MARGIN = 0.01
SETTLE_STEPS = 10
MAX_TRIES = 20


def plan_rng(task, init, cond):
    return np.random.default_rng(zlib.crc32(f"activation|{task}|{init}|{cond}".encode()))


class Displacer:
    def __init__(self, env):
        self.env = env
        m = env.env.sim.model
        self.body = {o: m.body_name2id(OBJ_BODY[o]) for o in OBJ_NAMES}
        self.table_geom = m.geom_name2id("table_collision")

        def subtree(b):
            out = {b}
            ch = True
            while ch:
                ch = False
                for i in range(m.nbody):
                    if m.body_parentid[i] in out and i not in out:
                        out.add(i); ch = True
            return out
        self.sub = {o: subtree(self.body[o]) for o in OBJ_NAMES}
        self.coll = {o: [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.sub[o]
                         and (m.geom_contype[g] or m.geom_conaffinity[g])] for o in OBJ_NAMES}
        self.qadr = {}
        for o in ["bowl", "plate", "cream_cheese", "wine_bottle"]:
            j = [k for k in range(m.njnt) if m.jnt_bodyid[k] == self.body[o]][0]
            assert m.jnt_type[j] == 0, "expected a free joint"
            self.qadr[o] = m.jnt_qposadr[j]

    @property
    def sim(self):
        return self.env.env.sim

    def pos(self, o):
        return self.sim.data.body_xpos[self.body[o]].copy()

    def check_a(self, o):
        p = self.pos(o)
        if np.any(np.abs(p[:2]) > TABLE_HALF - TABLE_MARGIN):
            return False, "off_table"
        d = self.sim.data; m = self.sim.model
        mine = set(self.coll[o])
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in mine) == (g2 in mine):
                continue
            other = g2 if g1 in mine else g1
            if other == self.table_geom or c.dist > -PEN_TOL:
                continue
            return False, f"penetration:{m.geom_bodyid[other]}"
        return True, ""

    def _hulls(self, q):
        """xy convex hulls (as half-plane equations) of the oriented bounding boxes of q's collision geoms."""
        from scipy.spatial import ConvexHull
        d = self.sim.data; m = self.sim.model
        out = []
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in self.coll[q]:
            c_loc, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            corners = (c_loc[None] + signs * h[None]) @ R.T + d.geom_xpos[g][None]
            try:
                out.append(ConvexHull(corners[:, :2]).equations)
            except Exception:            # degenerate (vertical thin geom): fall back to its bounding circle
                out.append(("circle", d.geom_xpos[g][:2].copy(), float(np.linalg.norm(h[:2]))))
        return out

    def check_c(self, o):
        """Center of o must not lie inside (or within 1 cm of) the table-plane projection of any collision-geom
        bounding box of another object or fixture."""
        p = self.pos(o)[:2]
        for q in OBJ_NAMES:
            if q == o:
                continue
            for h in self._hulls(q):
                if isinstance(h, tuple):
                    if np.linalg.norm(p - h[1]) < h[2] + FOOT_MARGIN:
                        return False, f"footprint:{q}"
                elif np.all(h[:, :2] @ p + h[:, 2] <= FOOT_MARGIN):
                    return False, f"footprint:{q}"
        return True, ""

    def _set_xy(self, o, xy):
        a = self.qadr[o]
        self.sim.data.qpos[a:a + 2] = xy
        self.sim.data.qvel[:] = 0.0
        self.sim.forward()

    def apply(self, o, d_xy, settle=True):
        """Displace o by d_xy (m) from the current state; returns (ok, reason, info)."""
        p0 = self.pos(o)
        a = self.qadr[o]
        q0 = self.sim.data.qpos[a:a + 3].copy()
        self._set_xy(o, q0[:2] + d_xy)
        target = p0.copy(); target[:2] += d_xy
        readback = float(np.abs(self.pos(o) - target).max())
        ok, why = self.check_a(o)
        if ok:
            ok, why = self.check_c(o)
        info = dict(readback_err_m=readback)
        if not ok or not settle:
            return ok, why, info
        for _ in range(SETTLE_STEPS):
            self.env.step(np.zeros(7))
        p1 = self.pos(o)
        info.update(settle_xy_m=float(np.linalg.norm(p1[:2] - target[:2])), settle_dz_m=float(p1[2] - p0[2]))
        if info["settle_xy_m"] > 0.002 or abs(info["settle_dz_m"]) > 0.005:
            return False, "settle", info
        return True, "", info

    def plan(self, o, dist_m, rng):
        """Search a feasible direction from the current (settled, undisplaced) state.
        Leaves the env in the displaced+settled state if feasible, else in the original state."""
        s0 = self.sim.get_state().flatten().copy()
        reasons = []
        for k in range(MAX_TRIES):
            ang = float(rng.uniform(0, 2 * np.pi))
            d = dist_m * np.array([np.cos(ang), np.sin(ang)])
            ok, why, info = self.apply(o, d)
            if ok:
                return dict(feasible=True, obj=o, dx=float(d[0]), dy=float(d[1]), angle=ang, tries=k + 1,
                            reject_reasons=reasons, **info)
            reasons.append(why)
            self.env.set_init_state(s0)
        return dict(feasible=False, obj=o, tries=MAX_TRIES, reject_reasons=reasons)
