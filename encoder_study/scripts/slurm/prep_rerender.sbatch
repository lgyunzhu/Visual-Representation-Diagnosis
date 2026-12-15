#!/bin/bash
# Strong setting data prep (LIBERO-Goal): re-render EVERY frame of all 50 demos with the eval renderer (no object changes)
# and encode -> aug/<enc>/<task>_rr.npz, packed into $S/aug_feats_goal_rr.tar (picked up by sweep.sbatch). train_bc.py RR=1 uses it.
#SBATCH --job-name=e442-prep-rr
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
unset LP_CATEGORY AUG
sed -n '/^S=/,/^cd \$S\/eecs442/p' $S/eecs442/sweep.sbatch | grep -v '^#SBATCH' > /tmp/prep_stage_$SLURM_JOB_ID.sh
source /tmp/prep_stage_$SLURM_JOB_ID.sh
export E442_SUITE=libero_goal; mkdir -p $T/data/libero_goal && ln -sf $S/data/libero_goal/*.hdf5 $T/data/libero_goal/
ENCS=${ENCS:-dinov2_b,clip_b16,r3m_50}
export AUG_TMP=$T/augimg AUG_OUT=$T/rr_out/aug AUG_ENCS=$ENCS AUG_STRIDE=1 AUG_ND=50
TASKS=$(python -c "from common import TASKS; print(' '.join(TASKS))")
for t in $TASKS; do python render_counterfactual.py render $t rr 1 0 > $T/logs/rr_render_$t.log 2>&1 & done; wait
for t in $TASKS; do tail -qn1 $T/logs/rr_render_$t.log; done
python render_counterfactual.py encode rr && cd $T/rr_out && tar cf $S/aug_feats_goal_rr.tar aug && ls -la $S/aug_feats_goal_rr.tar && echo PREP_RR_DONE
