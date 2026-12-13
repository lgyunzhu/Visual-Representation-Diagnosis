# Does bf16 autocast (used at eval time) change the features vs the fp32 features the policy was trained on?
# Measures the train/eval gap in the units the BC policy sees: per-dimension standardized by the training features.
import os, numpy as np, torch
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from common import *
torch.set_num_threads(16)
task = 'turn_on_the_stove'
f, demos = load_demo_list(task); imgs = upright(f[f'data/{demos[0]}/obs/agentview_rgb'][:64])
for en in ['r3m_50', 'vc1_b', 'dinov2_b']:
    F = np.load(f"{FEAT}/{en}/{task}.npz"); stored = F['agent_cls'][(F['demo'] == 0)][:64]
    tr = F['agent_cls'][F['demo'] < 10]; mu, sd = tr.mean(0), tr.std(0) + 1e-6
    enc = Encoder(en, device='cpu')
    with torch.no_grad():
        c32, _ = enc(imgs)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            x = torch.as_tensor(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float() / 255.
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
            x = (x - enc.mean) / enc.std
            if enc.kind == 'r3m': c16 = enc.m(x).float()
            elif enc.kind == 'vc1': c16 = enc.m.forward_features(x).float()[:, 0]
            else: c16 = enc.m(pixel_values=x).pooler_output.float()
    z = lambda a: (a - mu) / sd
    gap16 = np.abs(z(c16.numpy()) - z(stored)).mean(); gap32 = np.abs(z(c32.numpy()) - z(stored)).mean()
    print(f'{en:9s} mean |standardized diff| vs stored train feats: fp32={gap32:.3f}  bf16={gap16:.3f}  '
          f'(frame-to-frame spread {np.abs(np.diff(z(stored), axis=0)).mean():.3f})', flush=True)
