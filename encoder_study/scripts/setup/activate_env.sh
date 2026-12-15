# source this on Great Lakes (login or compute node) to get the eecs442 env
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
module load mamba 2>/dev/null || module load python3.10-anaconda 2>/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $S/envs/eecs442
export E442_DATA=$S/data/datasets/libero HF_HOME=$S/cache/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $S/eecs442
