"""Frozen visual encoder wrappers with a common interface.

    enc = build_encoder(name)                    # frozen, eval(), on device
    x   = enc.preprocess_batch(uint8 [B,H,W,3])  # ORIENTED images (common.orient applied before);
                                                 # bicubic 128->224, encoder-specific normalisation
    out = enc(x)                                 # dict(grid=[B,64,D], glob=[B,D])  (fp32)

`encode_images(enc, uint8_imgs_oriented)` is THE single path used by the feature cache and by the
online rollout code (so cached and online features come from identical preprocessing).
Sources / checkpoints are recorded in ENCODER_SOURCES (summarized in phase0/README.md, section 3).
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P0 = os.environ["P0"]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OPENAI_MEAN, OPENAI_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

ENCODER_SOURCES = {
    "dinov2": "HF transformers `facebook/dinov2-base` (ViT-B/14, no registers); grid = last_hidden_state patch tokens (16x16 at 224, after final LayerNorm) -> adaptive_avg_pool 8x8; glob = CLS",
    "r3m": "R3M ResNet-50 checkpoint (official Google-Drive link from facebookresearch/r3m `load_r3m('resnet50')`, file r3m_50/model.pt, `module.convnet.*` weights) loaded into torchvision resnet50; grid = layer4 (7x7) -> bilinear 8x8; glob = global-avg-pooled 2048-d (= R3M embedding)",
    "clip": "open_clip `ViT-B-16` pretrained='openai'; grid = ln_post(patch tokens) 14x14 -> adaptive_avg_pool 8x8 (768-d, pre-projection); glob = ln_post(CLS) (768-d, pre-projection)",
    "siglip": "HF transformers `google/siglip-base-patch16-224` vision tower; grid = post_layernorm patch tokens 14x14 -> adaptive_avg_pool 8x8; glob = MAP-head pooler_output (SigLIP has no CLS)",
    "vc1": "VC-1 base official checkpoint https://dl.fbaipublicfiles.com/eai-vc/vc1_vitb.pth (MAE ViT-B/16) loaded into timm `vit_base_patch16_224`; grid = final-norm patch tokens 14x14 -> adaptive_avg_pool 8x8; glob = CLS (as in eai-vc `use_cls=True`)",
    "theia": "NOT INSTALLED: HF `theaiinstitute/theia-base-patch16-224-cddsv` needs trust_remote_code (blocked in this session), see phase0/README.md, section 3.md",
}


def _vit_grid(tokens_hw, h, w):
    """tokens [B, h*w, D] -> [B, 64, D] via adaptive average pooling to 8x8."""
    B, N, D = tokens_hw.shape
    x = tokens_hw.transpose(1, 2).reshape(B, D, h, w)
    x = F.adaptive_avg_pool2d(x, 8)
    return x.flatten(2).transpose(1, 2)


class Enc(nn.Module):
    name = "base"; dim = 0
    mean, std = IMAGENET_MEAN, IMAGENET_STD

    def preprocess_batch(self, imgs):
        """imgs: uint8 numpy/tensor [B,H,W,3] already oriented -> float [B,3,224,224] normalised."""
        if isinstance(imgs, np.ndarray):
            imgs = torch.from_numpy(np.ascontiguousarray(imgs))
        dev = next(self.parameters()).device
        x = imgs.to(dev).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        x = x.clamp(0.0, 1.0)
        m = torch.tensor(self.mean, device=dev).view(1, 3, 1, 1)
        s = torch.tensor(self.std, device=dev).view(1, 3, 1, 1)
        return (x - m) / s

    def preprocess(self, img):
        return self.preprocess_batch(img[None])[0]


class DINOv2(Enc):
    name, dim = "dinov2", 768

    def __init__(self, random_init=False):
        super().__init__()
        from transformers import Dinov2Model, Dinov2Config
        if random_init:
            self.m = Dinov2Model(Dinov2Config.from_pretrained("facebook/dinov2-base"))
        else:
            self.m = Dinov2Model.from_pretrained("facebook/dinov2-base")

    def forward(self, x):
        h = self.m(pixel_values=x).last_hidden_state          # [B, 1+256, 768], final LN applied
        return dict(grid=_vit_grid(h[:, 1:], 16, 16), glob=h[:, 0])


class R3M(Enc):
    name, dim = "r3m", 2048

    def __init__(self, random_init=False):
        super().__init__()
        import torchvision
        net = torchvision.models.resnet50(weights=None)
        net.fc = nn.Identity()
        if not random_init:
            sd = torch.load(os.path.join(P0, "cache/r3m/r3m_50/model.pt"), map_location="cpu")["r3m"]
            sd = {k[len("module.convnet."):]: v for k, v in sd.items() if k.startswith("module.convnet.")}
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert not unexpected and all(k.startswith("fc.") for k in missing), (missing, unexpected)
        self.net = net

    def forward(self, x):
        n = self.net
        h = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        h = n.layer4(n.layer3(n.layer2(n.layer1(h))))           # [B, 2048, 7, 7]
        glob = torch.flatten(n.avgpool(h), 1)
        grid = F.interpolate(h, size=(8, 8), mode="bilinear", align_corners=False)
        return dict(grid=grid.flatten(2).transpose(1, 2), glob=glob)


class CLIP(Enc):
    name, dim = "clip", 768
    mean, std = OPENAI_MEAN, OPENAI_STD

    def __init__(self, random_init=False):
        super().__init__()
        import open_clip
        m = open_clip.create_model("ViT-B-16", pretrained=None if random_init else "openai")
        self.v = m.visual

    def forward(self, x):
        v = self.v
        x = v.conv1(x)
        B, C, h, w = x.shape
        x = x.reshape(B, C, h * w).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(B, 1, C, dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2) if not getattr(v.transformer, "batch_first", False) else x
        x = v.transformer(x)
        x = x.permute(1, 0, 2) if not getattr(v.transformer, "batch_first", False) else x
        x = v.ln_post(x)
        return dict(grid=_vit_grid(x[:, 1:], h, w), glob=x[:, 0])


class SigLIP(Enc):
    name, dim = "siglip", 768
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    def __init__(self, random_init=False):
        super().__init__()
        from transformers import SiglipVisionModel, SiglipVisionConfig
        if random_init:
            self.m = SiglipVisionModel(SiglipVisionConfig.from_pretrained("google/siglip-base-patch16-224"))
        else:
            self.m = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")

    def forward(self, x):
        o = self.m(pixel_values=x)
        return dict(grid=_vit_grid(o.last_hidden_state, 14, 14), glob=o.pooler_output)


class VC1(Enc):
    name, dim = "vc1", 768

    def __init__(self, random_init=False):
        super().__init__()
        import timm
        self.m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        if not random_init:
            sd = torch.load(os.path.join(P0, "cache/vc1/vc1_vitb.pth"), map_location="cpu")["model"]
            sd = {k: v for k, v in sd.items() if k != "mask_token"}
            missing, unexpected = self.m.load_state_dict(sd, strict=False)
            assert not unexpected and not [k for k in missing if not k.startswith("head")], (missing, unexpected)

    def forward(self, x):
        h = self.m.forward_features(x)                         # [B, 197, 768] after final norm
        return dict(grid=_vit_grid(h[:, 1:], 14, 14), glob=h[:, 0])


REGISTRY = {"dinov2": DINOv2, "r3m": R3M, "clip": CLIP, "siglip": SigLIP, "vc1": VC1}


def build_encoder(name, device="cuda", random_init=False, seed=0):
    """name may end with '_rand' for a randomly initialised copy of the same architecture."""
    if name.endswith("_rand"):
        name, random_init = name[:-5], True
    if random_init:
        torch.manual_seed(seed)
    enc = REGISTRY[name](random_init=random_init)
    enc.name = name + ("_rand" if random_init else "")
    enc.eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def encode_images(enc, imgs_oriented, batch_size=256):
    """THE preprocessing+encoding path shared by the cache and the online rollout.
    imgs_oriented: uint8 [N,H,W,3] (common.orient already applied). Returns fp32 torch on device."""
    grids, globs = [], []
    for i in range(0, len(imgs_oriented), batch_size):
        o = enc(enc.preprocess_batch(imgs_oriented[i:i + batch_size]))
        grids.append(o["grid"].float()); globs.append(o["glob"].float())
    return dict(grid=torch.cat(grids), glob=torch.cat(globs))
