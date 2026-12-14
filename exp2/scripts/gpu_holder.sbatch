#!/bin/bash
#SBATCH --job-name=EXP2
#SBATCH --account=YOUR_ACCOUNT        # edit for your cluster
#SBATCH --partition=YOUR_PARTITION    # edit for your cluster
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --output=gpu_holder_%j.log
# Holds an allocation; work is launched into it with `srun --jobid=$JOBID --overlap ...`.
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
echo "host=$(hostname) start=$(date)"; nproc; nvidia-smi
sleep infinity
