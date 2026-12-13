#!/bin/bash
# Phase-1 data prep for one LIBERO suite ($E442_SUITE): frozen features for $ENCS on all demos, then counterfactual
# augmentation sets (irr4, ctl1) for the first 10 demos. Outputs single tars on scratch (file-count quota!).
#SBATCH --job-name=e442-prep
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
SU=${E442_SUITE:?}; ENCS=${ENCS:-dinov2_b,clip_b16,r3m_50}
mkdir -p $T/data/$SU && ln -sf $S/data/$SU/*.hdf5 $T/data/$SU/
python -c "from common import TASKS, irrelevant, RELEVANT; [print(t, RELEVANT[t], irrelevant(t)) for t in TASKS]"
# features: extract_features.py writes $E442_DATA/features/<enc>/<task>.npz and skips existing; goal tasks are already there
python extract_features.py $ENCS 2>&1 | grep -v Warning | tail -40
cd $T/data && tar cf $S/feat_extra_$SU.tar $(python -c "
import sys; sys.path.insert(0, '$S/eecs442'); from common import TASKS
print(' '.join(f'features/{e}/{t}.npz' for e in '$ENCS'.split(',') for t in TASKS))") && cd $S/eecs442 && echo "features tar: $(ls -la $S/feat_extra_$SU.tar)"
export AUG_TMP=$T/augimg AUG_OUT=$T/aug_out/aug AUG_ENCS=$ENCS
TASKS=$(python -c "from common import TASKS; print(' '.join(TASKS))")
for t in $TASKS; do python render_counterfactual.py render $t irr4 4 0.05 > logs/aug_render_$t.log 2>&1 & done; wait
for t in $TASKS; do python render_counterfactual.py render $t ctl1 1 0 >> logs/aug_render_$t.log 2>&1 & done; wait
for t in $TASKS; do tail -qn2 logs/aug_render_$t.log; done
python render_counterfactual.py encode irr4 && python render_counterfactual.py encode ctl1
cd $T/aug_out && tar cf $S/aug_feats_$SU.tar aug && ls -la $S/aug_feats_$SU.tar && echo PREP_DONE
