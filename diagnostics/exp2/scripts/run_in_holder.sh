#!/bin/bash
# usage: run_in_holder.sh <jobid> <ncpus> <logname> <command...>   (runs inside an EXP2 holder allocation)
J=$1; C=$2; L=$3; shift 3
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONWARNINGS=ignore
cd $REPO/exp2
srun --jobid=$J --overlap -n 1 -c $C bash -c "source $REPO/phase0/env.sh; export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; cd $REPO/exp2; $*" > $SCRATCH/phase0/activation/logs/$L.log 2>&1
