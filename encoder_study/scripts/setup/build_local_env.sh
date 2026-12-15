#!/bin/bash -l
# Build a relocatable venv on login-node local /tmp (fast disk), then write it to scratch as ONE tar file.
set -x
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
B=/tmp/e442build_$USER; rm -rf $B; mkdir -p $B
module load python3.10-anaconda
which python3; python3 -V
python3 -m venv $B/venv
source $B/venv/bin/activate
export PIP_CACHE_DIR=$S/cache/pip
pip install -q --upgrade pip setuptools wheel
echo "=== torch $(date +%T)"
pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple || exit 1
echo "=== deps $(date +%T)"
pip install -q "numpy<2" h5py easydict hydra-core omegaconf einops matplotlib opencv-python-headless imageio tqdm pyyaml \
  cloudpickle gym==0.26.2 mujoco==2.3.7 robosuite==1.4.1 bddl==1.0.1 future transformers timm huggingface_hub accelerate \
  scikit-learn pandas termcolor thop safetensors tabulate PyOpenGL
python -c "import torch; assert torch.__version__.startswith('2.6.0'), torch.__version__"
python -c "import torch, robosuite, mujoco, transformers; print(torch.__version__, robosuite.__version__, transformers.__version__)"
du -sh $B/venv
echo "=== tar $(date +%T)"
tar cf $S/venv_local.tar -C $B venv && ls -la $S/venv_local.tar
echo "=== weights $(date +%T)"
export HF_HOME=$S/cache/hf
python - <<'PY' 2>&1 | grep -v -i warn | tail -6
from huggingface_hub import snapshot_download
for r in ['facebook/dinov2-base', 'openai/clip-vit-base-patch16', 'google/siglip-base-patch16-224',
          'theaiinstitute/theia-base-patch16-224-cddsv', 'facebook/deit-base-patch16-224']:
    snapshot_download(r, allow_patterns=['*.json', '*.safetensors', '*.py', '*.txt', '*.model']); print('ok', r)
PY
cd $S/cache && tar cf $S/hf_cache.tar hf && ls -la $S/hf_cache.tar
cd $S/eecs442 && tar cf $S/libero_code.tar LIBERO && ls -la $S/libero_code.tar
cd $S/data/datasets/libero && tar cf $S/feat_states.tar features states_goal && ls -la $S/feat_states.tar
rm -rf $B
echo "BUILD_DONE $(date +%T)"
