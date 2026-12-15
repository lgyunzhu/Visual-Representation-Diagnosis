#!/bin/bash
#SBATCH --job-name=EXP2
#SBATCH --account=YOUR_ACCOUNT        # edit for your cluster
#SBATCH --partition=YOUR_PARTITION    # edit for your cluster
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=cpu_holder_%j.log
# Holds a CPU allocation; work is launched into it with `srun --jobid=$JOBID --overlap ...`.
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
echo "host=$(hostname) start=$(date)"; nproc; df -h $SCRATCH
sleep infinity
