"""CPU smoke test of training / oracle / probe code paths on fake features (enc='fake', D=16)."""
import sys, os; sys.path.insert(0, os.path.expandvars('$REPO/phase0'))
import time, torch
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
from src.train import train, load_policy
t=time.time()
m,an,info=train("visual",enc="fake",seed=0,hp=dict(steps=300,warmup=20),run_name="smoke/visual_fake",device="cpu",eval_every=100)
print("visual", info["n_train_frames"], info["n_val_frames"], info["final_heldout_l1"], info["n_params"], f"{time.time()-t:.0f}s", flush=True)
t=time.time()
m2,an2,info2=train("oracle",seed=0,hp=dict(steps=300,warmup=20),run_name="smoke/oracle",device="cpu",eval_every=100)
print("oracle", info2["n_train_frames"], info2["final_heldout_l1"], info2["n_params"], f"{time.time()-t:.0f}s", flush=True)
from src.oracle import OraclePolicy
o=OraclePolicy(); x=torch.randn(4,o.in_dim); tk=torch.zeros(4,dtype=torch.long); o.eval()
y0=o(x,tk); o.set_mask_groups(["gripper"]); y1=o(x,tk)
a,b=o.slices["gripper"]; print("slices", o.slices, "mask zeros", int((o.input_mask==0).sum()), "output changed", (y0-y1).abs().max().item())
x2=x.clone(); x2[:,a:b]=999; print("masked group ignored:", (o(x2,tk)-y1).abs().max().item())
mp,anp,ip=load_policy("smoke/visual_fake",device="cpu"); print("reload ok", type(mp).__name__, flush=True)
import scripts.train_probes as tp
tp.PROBE_HP.update(steps=300)
tp.main("fake", device="cpu", groups=["gripper","articulated"], inlp_rounds=2)
print("probe smoke ok")
