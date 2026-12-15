# Source this in every shell / job:  source <repo>/phase0/env.sh
# Required before sourcing: SCRATCH = a large writable directory (data, caches, checkpoints, outputs go to $SCRATCH/phase0).
: "${SCRATCH:?set SCRATCH to a large writable directory before sourcing env.sh}"
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # repository root
export P0=$SCRATCH/phase0
export P0_CODE=$REPO/phase0
export HF_HOME=$P0/cache/hf
export TORCH_HOME=$P0/cache/torch
export PIP_CACHE_DIR=$P0/cache/pip
export XDG_CACHE_HOME=$P0/cache/xdg
export CONDA_PKGS_DIRS=$P0/cache/conda_pkgs
export MPLCONFIGDIR=$P0/cache/mpl
export WANDB_DIR=$P0/logs
export MUJOCO_GL=egl                     # use osmesa on CPU-only nodes
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=$P0/libero_config
export LIBERO_DIR=${LIBERO_DIR:-$P0/LIBERO}          # LIBERO checkout (commit 8f1084e, unmodified)
export PYTHONPATH=$P0_CODE:$LIBERO_DIR:${PYTHONPATH}
export PYTHONNOUSERSITE=1
export P0_ENV=${P0_ENV:-$P0/envs/p0}                 # Python environment (see phase0/requirements.txt)
export PATH=$P0_ENV/bin:$PATH
export TMPDIR=$P0/tmp; mkdir -p $TMPDIR
