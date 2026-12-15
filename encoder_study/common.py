import os, json, h5py, numpy as np, torch
ROOT = os.environ.get("E442_DATA", "/data/lyd/datasets/libero")  # iral default; Great Lakes sets E442_DATA
SUITE = os.environ.get("E442_SUITE", "libero_goal")  # libero_goal (the 442 study) | libero_spatial | libero_object | libero_10
DATA = f"{ROOT}/{SUITE}"
FEAT = f"{ROOT}/features"
STATE = f"{ROOT}/states_goal"
TASKS = ['open_the_middle_drawer_of_the_cabinet', 'put_the_bowl_on_the_stove', 'put_the_wine_bottle_on_top_of_the_cabinet',
 'open_the_top_drawer_and_put_the_bowl_inside', 'put_the_bowl_on_top_of_the_cabinet', 'push_the_plate_to_the_front_of_the_stove',
 'put_the_cream_cheese_in_the_bowl', 'turn_on_the_stove', 'put_the_bowl_on_the_plate', 'put_the_wine_bottle_on_the_rack']
OBJS = ['akita_black_bowl_1', 'cream_cheese_1', 'plate_1', 'wine_bottle_1']
# target (manipulated) object per task; None = articulated fixture (drawer / stove knob)
TARGET = {'open_the_middle_drawer_of_the_cabinet': None, 'put_the_bowl_on_the_stove': 'akita_black_bowl_1',
 'put_the_wine_bottle_on_top_of_the_cabinet': 'wine_bottle_1', 'open_the_top_drawer_and_put_the_bowl_inside': 'akita_black_bowl_1',
 'put_the_bowl_on_top_of_the_cabinet': 'akita_black_bowl_1', 'push_the_plate_to_the_front_of_the_stove': 'plate_1',
 'put_the_cream_cheese_in_the_bowl': 'cream_cheese_1', 'turn_on_the_stove': None, 'put_the_bowl_on_the_plate': 'akita_black_bowl_1',
 'put_the_wine_bottle_on_the_rack': 'wine_bottle_1'}

# task-relevant movable objects = target + destination object (when the destination is a movable object, not a fixture)
RELEVANT = {t: ([o] if o else []) for t, o in TARGET.items()}
RELEVANT['put_the_bowl_on_the_plate'] = ['akita_black_bowl_1', 'plate_1']
RELEVANT['put_the_cream_cheese_in_the_bowl'] = ['cream_cheese_1', 'akita_black_bowl_1']
def irrelevant(task): return [o for o in OBJS if o not in RELEVANT[task]]
RES = int(os.environ.get('E442_RES', '128'))  # sim camera resolution (eval + re-renders); teammates: 224
MAXT = int(os.environ.get('MAXT', 0)) or {'libero_goal': 300, 'libero_spatial': 300, 'libero_object': 300, 'libero_10': 520}[SUITE]  # eval step limit (env MAXT overrides)


def _suite_from_bddl(suite):
    """Other suites: task list from the LIBERO benchmark, and per task the movable objects (bddl :objects) and the
    task-relevant ones (bddl :obj_of_interest). irrelevant = movable objects that are not of interest."""
    import re
    from libero.libero import benchmark, get_libero_path
    b = benchmark.get_benchmark_dict()[suite](); tasks = b.get_task_names(); objs, rel = {}, {}
    for i, t in enumerate(tasks):
        tk = b.get_task(i); txt = open(os.path.join(get_libero_path('bddl_files'), tk.problem_folder, tk.bddl_file)).read()
        ob = re.search(r'\(:objects(.*?)\)', txt, re.S).group(1)
        objs[t] = [w for ln in ob.splitlines() if ' - ' in ln for w in ln.split(' - ')[0].split()]  # 'a b - type' lines
        m = re.search(r'\(:obj_of_interest(.*?)\)', txt, re.S); rel[t] = m.group(1).split() if m else []
    return tasks, objs, rel


if SUITE != 'libero_goal':
    # cached from vanilla LIBERO (LIBERO-plus registers thousands of variants under the same suite name)
    _meta_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'suite_meta_{SUITE}.json')
    if os.path.exists(_meta_f): TASKS, _OBJS_T, _REL_T = json.load(open(_meta_f))
    else:
        TASKS, _OBJS_T, _REL_T = _suite_from_bddl(SUITE); json.dump([TASKS, _OBJS_T, _REL_T], open(_meta_f, 'w'), indent=0)
    RELEVANT = {t: [o for o in _OBJS_T[t] if o in _REL_T[t]] for t in TASKS}
    TARGET = {t: (RELEVANT[t][0] if RELEVANT[t] else None) for t in TASKS}
    OBJS = sorted({o for t in TASKS for o in _OBJS_T[t]})
    def irrelevant(task): return [o for o in _OBJS_T[task] if o not in _REL_T[task]]

ENCODERS = {
  # name: (hf id, mean, std, kind)
  'dinov2_b': ('facebook/dinov2-base', (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 'dino'),
  'clip_b16': ('openai/clip-vit-base-patch16', (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758), 'clip'),
  'siglip_b16': ('google/siglip-base-patch16-224', (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 'siglip'),
  'theia_b': ('theaiinstitute/theia-base-patch16-224-cddsv', (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 'theia'),
  # robot-specific encoders, local checkpoints (R3M: Google Drive release; VC-1: dl.fbaipublicfiles.com/eai-vc/vc1_vitb.pth)
  'r3m_50': ('r3m50/model.pt', (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 'r3m'),
  'vc1_b': ('vc1_vitb.pth', (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 'vc1'),
}
CKPT = os.environ.get("E442_CKPT", "/data/lyd/checkpoints/e442")


def load_r3m(path):
    """R3M ResNet-50: torchvision resnet50 without fc; output = 2048-d avg-pooled feature."""
    import torchvision
    m = torchvision.models.resnet50(weights=None); m.fc = torch.nn.Identity()
    sd = torch.load(path, map_location='cpu', weights_only=True)['r3m']
    sd = {k[len('module.convnet.'):]: v for k, v in sd.items() if k.startswith('module.convnet.')}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not [k for k in unexpected if not k.startswith('fc.')], (missing[:5], unexpected[:5])
    return m


def load_vc1(path):
    """VC-1 base: MAE-pretrained ViT-B/16 (timm layout). Output as in vc_models: final norm, CLS token."""
    import timm
    m = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0, global_pool='token')
    sd = torch.load(path, map_location='cpu', weights_only=True)['model']
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and set(unexpected) <= {'mask_token'}, (missing[:5], unexpected[:5])
    return m


def load_theia(hf):
    """Theia's remote code calls from_pretrained inside __init__, which breaks under transformers' meta-device
    loading. Build the module normally and load the safetensors weights by hand."""
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cfg = AutoConfig.from_pretrained(hf, trust_remote_code=True)
    cls = get_class_from_dynamic_module(cfg.auto_map['AutoModel'], hf)
    m = cls(cfg)
    sd = load_file(hf_hub_download(hf, 'model.safetensors'))
    # checkpoint uses the old HF ViT key layout; remap to the current one
    ren = [('.encoder.layer.', '.layers.'), ('.attention.attention.query.', '.attention.q_proj.'),
           ('.attention.attention.key.', '.attention.k_proj.'), ('.attention.attention.value.', '.attention.v_proj.'),
           ('.attention.output.dense.', '.attention.o_proj.'), ('.intermediate.dense.', '.mlp.fc1.'), ('.output.dense.', '.mlp.fc2.')]
    def remap(k):
        for a, b in ren: k = k.replace(a, b)
        return k
    sd = {remap(k): v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if k.startswith('backbone')], missing[:5]
    return m


class Encoder(torch.nn.Module):
    """Frozen encoder: uint8 HWC images (any size) -> (cls/pooled [N,D], patch-mean [N,D])."""
    def __init__(self, name, device='cuda'):
        super().__init__()
        hf, mean, std, kind = ENCODERS[name]
        from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel
        if kind == 'dino': self.m = AutoModel.from_pretrained(hf)
        elif kind == 'clip': self.m = CLIPVisionModel.from_pretrained(hf)
        elif kind == 'theia': self.m = load_theia(hf)
        elif kind == 'r3m': self.m = load_r3m(f"{CKPT}/{hf}")
        elif kind == 'vc1': self.m = load_vc1(f"{CKPT}/{hf}")
        else: self.m = SiglipVisionModel.from_pretrained(hf)
        self.kind = kind; self.m.eval().to(device).requires_grad_(False); self.device = device
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1); self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def forward(self, imgs_uint8):  # np [N,H,W,3] upright
        x = torch.as_tensor(np.ascontiguousarray(imgs_uint8), device=self.device).permute(0, 3, 1, 2).float() / 255.
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        if self.kind in ('r3m', 'vc1'):
            # fp32 always: their training features were extracted in fp32 on CPU, and bf16 at eval time shifts the
            # standardized features by 40-65% of the frame-to-frame variation (see check_precision.py)
            with torch.autocast('cuda', enabled=False):
                if self.kind == 'r3m':  # CNN: the global avg-pooled feature is already the spatial mean
                    g = self.m(x).float(); return g, g
                h = self.m.forward_features(x).float()  # [N, 1+P, D], final norm applied
            return h[:, 0], h[:, 1:].mean(1)
        if self.kind == 'theia':  # theia backbone is a DeiT; forward_feature returns [N, 1+P, D] tokens
            with torch.autocast('cuda' if self.device == 'cuda' else 'cpu', dtype=torch.bfloat16, enabled=self.device == 'cuda'):
                h = self.m.forward_feature(x, do_rescale=False, do_resize=False, do_normalize=False).float()
            return h[:, 0], h[:, 1:].mean(1)
        with torch.autocast('cuda' if self.device == 'cuda' else 'cpu', dtype=torch.bfloat16, enabled=self.device == 'cuda'):
            out = self.m(pixel_values=x)
        h = out.last_hidden_state.float()
        cls = out.pooler_output.float()
        pm = h.mean(1) if self.kind == 'siglip' else h[:, 1:].mean(1)
        return cls, pm


def upright(img):  # robosuite renders / stored frames are upside-down
    return img[..., ::-1, :, :] if img.ndim == 4 else img[::-1]


def load_demo_list(task):
    f = h5py.File(f"{DATA}/{task}_demo.hdf5", 'r')
    demos = sorted(f['data'].keys(), key=lambda s: int(s.split('_')[1]))
    return f, demos
