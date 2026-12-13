#!/bin/bash
# Render + encode the counterfactual augmentation sets (irr4: 4 irrelevant-object layouts per frame; ctl1: plain re-render).
#SBATCH --job-name=e442-aug
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
unset LP_CATEGORY
sed -n '/^S=/,/^cd \$S\/eecs442/p' $S/eecs442/sweep.sbatch | grep -v '^#SBATCH' > /tmp/aug_stage_$SLURM_JOB_ID.sh
source /tmp/aug_stage_$SLURM_JOB_ID.sh
mkdir -p $T/data/libero_goal && ln -sf $S/data/libero_goal/*.hdf5 $T/data/libero_goal/
export AUG_TMP=$T/augimg AUG_OUT=$T/aug_out/aug
TASKS=$(python -c "from common import TASKS; print(' '.join(TASKS))")
for t in $TASKS; do python render_counterfactual.py render $t irr4 4 0.05 > logs/aug_render_$t.log 2>&1 & done; wait
for t in $TASKS; do python render_counterfactual.py render $t ctl1 1 0 >> logs/aug_render_$t.log 2>&1 & done; wait
tail -qn1 logs/aug_render_*.log
python render_counterfactual.py encode irr4 && python render_counterfactual.py encode ctl1
cd $T/aug_out && tar cf $S/aug_feats.tar aug && ls -la $S/aug_feats.tar && echo AUG_DONE
