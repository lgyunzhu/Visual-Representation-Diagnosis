# CPU sanity check for the new encoders: load, run on a few real demo frames, print shapes / speed.
import os, time; os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch; torch.set_num_threads(8)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from common import *
f, demos = load_demo_list(TASKS[8]); imgs = upright(f[f'data/{demos[0]}/obs/agentview_rgb'][:32])
for en in ['r3m_50', 'vc1_b']:
    enc = Encoder(en, device='cpu'); t0 = time.time(); c, p = enc(imgs)
    print(en, tuple(c.shape), tuple(p.shape), f'{32 / (time.time() - t0):.1f} img/s', 'std over frames', c.std(0).mean().item(), 'finite', torch.isfinite(c).all().item())
