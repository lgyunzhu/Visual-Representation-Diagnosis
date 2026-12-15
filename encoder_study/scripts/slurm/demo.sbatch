#!/bin/bash
# Demo: for the 3 (encoder, task) pairs where train-time irrelevant-info removal helped most in L1, rerun
# baseline vs removal policy under large irrelevant-object shifts with 50 paired episodes, saving 8 rollout videos each.
#SBATCH --job-name=e442-demo
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
# reuse the staging part of sweep.sbatch (everything before the run_sweep line)
sed -n '/^S=/,/^cd \$S\/eecs442/p' $S/eecs442/sweep.sbatch | grep -v '^#SBATCH' > /tmp/demo_stage_$SLURM_JOB_ID.sh
source /tmp/demo_stage_$SLURM_JOB_ID.sh
python pick_demo.py > logs/demo_pick.txt; cat logs/demo_pick.txt
grep -v '^#' logs/demo_pick.txt | while read E TK; do
  for PB in irrel_large tinlpP_irrel+irrel_large; do
    PERTURB=$PB RUN_TAG=_demo-$PB SAVE_VIDEO=8 python train_bc.py $E $TK 10 50 0 > logs/demo_${E}_${TK}_$PB.log 2>&1 &
  done
done
wait; grep -h RESULT logs/demo_*.log | cut -c1-300
echo "DEMO_DONE $(date)"
