import sys, os; sys.path.insert(0, os.path.expandvars('$REPO/phase0'))
import torch; torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
import scripts.train_probes as tp
tp.PROBE_HP.update(steps=2000); tp.main("fake", device="cpu", groups=["gripper"], inlp_rounds=4)
