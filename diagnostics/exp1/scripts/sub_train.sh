#!/bin/bash
# usage: sub_train.sh NAME DATA [extra args]   -> trains NAME_s0..s2
name=$1; data=$2; shift 2
for s in 0 1 2; do
  sbatch --cpus-per-task 8 --mem 24G --time 2:00:00 $REPO/exp1/scripts/cpu_job.sbatch "python scripts/train_z.py --run ${name}_s$s --data $data --seed $s $*"
done
