#!/bin/bash
#SBATCH --job-name=phase0
#SBATCH --account=YOUR_ACCOUNT        # edit for your cluster
#SBATCH --partition=YOUR_PARTITION    # edit for your cluster
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --output=holder_%j.log
# Holds an L40s allocation; work is launched into it with `srun --jobid=$JOBID --overlap ...`.
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
nvidia-smi; python --version; df -h $SCRATCH
sleep infinity
