#!/bin/bash
#SBATCH --job-name=phase0
#SBATCH --account=YOUR_ACCOUNT        # edit for your cluster
#SBATCH --partition=YOUR_PARTITION    # edit for your cluster
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=cpu_%j.log
# Usage: sbatch [--cpus-per-task N] cpu_job.sbatch "<command>"   (CPU-only; OSMesa rendering)
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
cd $REPO/phase0
echo "host=$(hostname) start=$(date)"; echo "CMD: $1"
eval "$1"
echo "end=$(date) rc=$?"
