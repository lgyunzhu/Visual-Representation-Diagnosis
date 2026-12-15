#!/bin/bash
# Run arbitrary train_bc.py commands ($CMDS, ';'-separated, run in parallel) with the standard staging from sweep.sbatch.
#SBATCH --job-name=e442-cmd
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
sed -n '/^S=/,/^cd \$S\/eecs442/p' $S/eecs442/sweep.sbatch | grep -v '^#SBATCH' > /tmp/cmd_stage_$SLURM_JOB_ID.sh
source /tmp/cmd_stage_$SLURM_JOB_ID.sh
IFS=';' read -ra C <<< "$CMDS"
for c in "${C[@]}"; do echo "+ $c"; bash -c "$c" & done
wait; echo "CMD_DONE $(date)"
