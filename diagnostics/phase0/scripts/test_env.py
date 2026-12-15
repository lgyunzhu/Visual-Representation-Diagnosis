"""Step 1.5: create an OffScreenRenderEnv for one LIBERO-Goal task, reset to a provided init
state, take 10 random steps, save a rendered frame, time the steps."""
import os, sys, time, json
sys.path.insert(0, os.path.expandvars("$REPO/phase0"))
import numpy as np
from PIL import Image
from src.common import make_env, get_suite, orient, OUT, seed_all

seed_all(0)
out = os.path.join(OUT, "step1_env_test"); os.makedirs(out, exist_ok=True)
suite = get_suite()
tid = 8
t0 = time.time(); env = make_env(tid, suite=suite); t_make = time.time() - t0
env.reset()
obs = env.set_init_state(suite.get_task_init_states(tid)[0])
rng = np.random.default_rng(0)
times = []
for i in range(10):
    a = rng.uniform(-1, 1, 7); a[-1] = -1
    t0 = time.time(); obs, r, done, info = env.step(a); times.append(time.time() - t0)
Image.fromarray(obs["agentview_image"]).save(f"{out}/online_agentview_raw.png")
Image.fromarray(orient(obs["agentview_image"])).save(f"{out}/online_agentview_oriented.png")
res = dict(task=suite.get_task(tid).name, MUJOCO_GL=os.environ.get("MUJOCO_GL"),
           make_env_s=t_make, step_s_mean=float(np.mean(times)), step_s_max=float(np.max(times)),
           obs_keys=sorted(obs.keys()))
json.dump(res, open(f"{out}/result.json", "w"), indent=2)
print(json.dumps(res, indent=2))
env.close()
