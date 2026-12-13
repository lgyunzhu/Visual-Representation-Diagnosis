#!/bin/bash
#SBATCH --job-name=e442-prec
#SBATCH --account=eecs442f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
module load python3.10-anaconda
T=/tmp/e442c_${SLURM_JOB_ID:?}; mkdir -p $T/data; trap 'rm -rf $T' EXIT
tar xf $S/venv_local.tar -C $T; tar xf $S/hf_cache.tar -C $T; tar xf $S/ckpt_e442.tar -C $T
tar xf $S/feat_states.tar -C $T/data; tar xf $S/feat_extra_r3m_vc1.tar -C $T/data
mkdir -p $T/data/libero_goal; cp $S/data/libero_goal/turn_on_the_stove_demo.hdf5 $T/data/libero_goal/ 2>/dev/null || ls $S/data
export VIRTUAL_ENV=$T/venv PATH=$T/venv/bin:$PATH HF_HOME=$T/hf HF_HUB_OFFLINE=1 E442_DATA=$T/data E442_CKPT=$T/ckpt CUDA_VISIBLE_DEVICES=
cd $S/eecs442 && python check_precision.py 2>&1 | grep -v -i warn
