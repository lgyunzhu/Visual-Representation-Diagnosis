import sys,os; sys.path.insert(0,os.path.expandvars('$REPO/exp1')); sys.path.insert(0,os.path.expandvars('$REPO/phase0'))
import numpy as np, h5py, time
from src.common import make_env, TASKS, hdf5_path, demo_fixture_layout, apply_fixture_layout, orient, DATA_OBS_KEYS, CAMERAS
from src.scene import Scene
for tid in [1,6]:
    env=make_env(tid); env.reset(); sc=Scene(env)
    f=h5py.File(hdf5_path(TASKS[tid]),'r'); g=f['data/demo_3']; st=g['states'][:]
    apply_fixture_layout(env, demo_fixture_layout(g.attrs['model_file']))
    t0=time.time(); errs=[]
    for t in [0,20,40,len(st)-2]:
        sc.sim.set_state_from_flattened(st[t+1]); sc.apply_shifts({})
        im=sc.render()
        ref=np.stack([orient(g['obs'][DATA_OBS_KEYS[c]][t]) for c in CAMERAS])
        errs.append(np.abs(im.astype(float)-ref).mean())
    print(tid,'rerender vs hdf5 mean abs diff per frame', np.round(errs,2), (time.time()-t0)/4,'s/frame')
    sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({'plate':np.array([0.06,0])}); print('collide plate+6x', sc.collides(['plate']))
    sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({'plate':np.array([0,0.0])}); print('collide none', sc.collides(['plate','bowl','cheese','bottle']))
    sc.sim.set_state_from_flattened(st[1]); sc.apply_shifts({'bowl':np.array([0.0,0.3])}); print('collide far', sc.collides(['bowl']), sc.obj_pos('bowl'))
