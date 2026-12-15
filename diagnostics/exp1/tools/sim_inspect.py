import sys; sys.path.insert(0,os.path.expandvars('$REPO/phase0'))
import numpy as np, h5py
from src.common import make_env, TASKS, hdf5_path, demo_fixture_layout, apply_fixture_layout
from src.gt import MOVABLE
env=make_env(1); env.reset(); e=env.env; m=e.sim.model
for o in MOVABLE:
    bid=e.obj_body_id[o]; jn=[m.joint_id2name(j) for j in range(m.njnt) if m.jnt_bodyid[j]==bid]
    geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==bid or m.body_parentid[m.geom_bodyid[g]]==bid]
    print(o, bid, jn, 'ngeom',len(geoms), 'matid',set(m.geom_matid[geoms].tolist()), 'rgba', m.geom_rgba[geoms[0]], 'group', set(m.geom_group[geoms].tolist()), 'contype',set(m.geom_contype[geoms].tolist()))
for g in range(m.ngeom):
    n=m.geom_id2name(g) or ''
    if 'table' in n: print('table geom', g, n, m.geom_size[g], e.sim.data.geom_xpos[g], m.geom_contype[g])
print([m.body_id2name(i) for i in range(m.nbody)][:80])
print(hasattr(e,'_get_observations'))
f=h5py.File(hdf5_path(TASKS[1]),'r'); g=f['data/demo_0']; print(g.attrs.keys(), g['states'].shape, list(g['obs'].keys()))
