# List keys of the downloaded R3M / VC-1 checkpoints using safe (tensor-only) loading.
import torch
for p in ["/data/lyd/checkpoints/e442/vc1_vitb.pth", "/data/lyd/checkpoints/e442/r3m50/model.pt"]:
    try:
        c = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        print(p, "weights_only load failed:", str(e)[:300]); continue
    print(p, list(c.keys())[:6])
    sd = c.get("model", c.get("r3m", c))
    ks = list(sd.keys()); print(len(ks), ks[:4], ks[-4:])
