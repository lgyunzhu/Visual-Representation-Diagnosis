"""Download LIBERO-Goal hdf5 from the HF mirror used by LIBERO's own download script
(yifengzhu-hf/LIBERO-datasets) into $SCRATCH/phase0/data/raw/. Never overwrites."""
import os
from huggingface_hub import snapshot_download
raw = os.path.join(os.environ["P0"], "data", "raw")
os.makedirs(raw, exist_ok=True)
p = snapshot_download(repo_id="yifengzhu-hf/LIBERO-datasets", repo_type="dataset",
                      local_dir=raw, allow_patterns="libero_goal/*")
files = sorted(os.listdir(os.path.join(raw, "libero_goal")))
print(len(files), "files"); [print(f) for f in files]
