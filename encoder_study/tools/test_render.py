# CPU-only rendering test: Mesa llvmpipe through EGL, NVIDIA vendor hidden. Reports renderer + speed.
import os, time, numpy as np
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from common import *
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from OpenGL import GL
b = benchmark.get_benchmark_dict()['libero_goal'](); t = b.get_task(8)
env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file), camera_heights=128, camera_widths=128)
env.reset()
print('GL_RENDERER', GL.glGetString(GL.GL_RENDERER), flush=True)
print('PID', os.getpid(), flush=True)
t0 = time.time()
for _ in range(50): env.sim.forward(); o = env.env._get_observations(force_update=True)
print('50 renders %.2fs  img mean %.1f' % (time.time() - t0, o['agentview_image'].mean()), flush=True)
time.sleep(5)  # window for the nvidia-smi check
