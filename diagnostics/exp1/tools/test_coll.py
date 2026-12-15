import sys,os; sys.path.insert(0,os.path.expandvars('$REPO/exp1')); sys.path.insert(0,os.path.expandvars('$REPO/phase0'))
import numpy as np, h5py
from src.common import make_env, TASKS, hdf5_path, demo_fixture_layout, apply_fixture_layout
from src.scene import Scene, ALL_OBJ
env=make_env(1); env.reset(); sc=Scene(env); m=sc.sim.model
f=h5py.File(hdf5_path(TASKS[1]),'r'); g=f['data/demo_3']; st=g['states'][:]
apply_fixture_layout(env, demo_fixture_layout(g.attrs['model_file']))
sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({})
P={o:sc.obj_pos(o) for o in ALL_OBJ}; print(P)
for n in ['wooden_cabinet_1_main','flat_stove_1_main','wine_rack_1_main']: print(n, sc.sim.data.body_xpos[m.body_name2id(n)])
print('ncon',sc.sim.data.ncon, [(m.geom_id2name(sc.sim.data.contact[i].geom1), m.geom_id2name(sc.sim.data.contact[i].geom2), round(sc.sim.data.contact[i].dist,4)) for i in range(sc.sim.data.ncon)][:10])
d=(P['plate']-P['bowl'])[:2]
sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({'bowl':d}); print('bowl onto plate', sc.collides(['bowl']))
for n in ['wooden_cabinet_1_main','flat_stove_1_main']:
    d=(sc.sim.data.body_xpos[m.body_name2id(n)]-P['cheese'])[:2]
    sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({'cheese':d}); print('cheese into',n, sc.collides(['cheese']))
# fraction of random 6cm shifts accepted at t=0
rng=np.random.default_rng(0)
for o in ALL_OBJ:
    acc=0
    for k in range(100):
        a=rng.uniform(0,2*np.pi); sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({o:0.06*np.array([np.cos(a),np.sin(a)])}); acc+= not sc.collides([o])
    print(o,'6cm accept',acc/100)
