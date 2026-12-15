#!/bin/bash
# usage: sub_wait_train.sh NAME DATA WAITCMD  (WAITCMD: shell test that must succeed before training)
name=$1; data=$2; w=$3
for s in 0 1 2; do
  sbatch --cpus-per-task 8 --mem 24G --time 4:00:00 $REPO/exp1/scripts/cpu_job.sbatch "until $w; do sleep 30; done; python scripts/train_z.py --run ${name}_s$s --data $data --seed $s"
done
