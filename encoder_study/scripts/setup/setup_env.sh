#!/bin/bash -l
# Build the eecs442 conda env on Great Lakes scratch (run on a login node; pip installs only).
set -x
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
mkdir -p $S/eecs442/logs $S/data $S/cache $S/envs
module load mamba 2>/dev/null || module load python3.10-anaconda
export PIP_CACHE_DIR=$S/cache/pip CONDA_PKGS_DIRS=$S/cache/conda_pkgs
ENV=$S/envs/eecs442
echo "=== create $(date +%T)"
[ -d $ENV ] || conda create -y -p $ENV python=3.10 >/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate $ENV
echo "=== torch $(date +%T)"
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
echo "=== deps $(date +%T)"
pip install -q "numpy<2" h5py easydict hydra-core omegaconf einops matplotlib opencv-python-headless imageio tqdm pyyaml \
  cloudpickle gym==0.26.2 mujoco==2.3.7 robosuite==1.4.1 bddl==1.0.1 future transformers timm huggingface_hub accelerate \
  scikit-learn pandas termcolor thop safetensors tabulate PyOpenGL
echo "=== verify $(date +%T)"
python -c "import torch, robosuite, mujoco, transformers; print(torch.__version__, robosuite.__version__, mujoco.__version__, transformers.__version__)"
echo "SETUP_DONE $(date +%T)"
