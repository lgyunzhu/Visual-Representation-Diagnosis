#!/bin/bash
# Strong setting (close to the teammates' protocol): one multitask policy per encoder/seed, 50 demos/task, trained on
# live re-renders (RR, no stored-vs-render gap), no proprio input; eval 30 init states (interventions 20).
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
export MT=1 RR=1 PROPRIO=0 MT_CKPT=$PWD/mt_ckpt TAG_EXTRA=_mtrr PER_GPU=10; mkdir -p mt_ckpt
unset LP_CATEGORY AUG AUG_REP
E3="dinov2_b,clip_b16,r3m_50"; dep="${PREP_DEP:+--dependency=afterok:$PREP_DEP}"; ids=""
sub() { local id; id=$(sbatch --parsable --export=ALL $dep "$@"); dep="--dependency=afterany:$id"; ids="$ids $id"; }
NEVAL=30 SPECS="$E3:all:50:0,1,2:none,irrel_large" sub --job-name=st-base sweep.sbatch
NEVAL=20 SPECS="$E3:all:50:0,1,2:proj_target,proj_eef,inlp_target,inlp_eef" sub --job-name=st-used1 sweep.sbatch
NEVAL=20 SPECS="$E3:all:50:0,1,2:rand_target,rand_eef,inlpP_irrel,randP_irrel" sub --job-name=st-used2 sweep.sbatch
LP_CATEGORY="Objects Layout" SPECS="$E3:all:50:0,1:none" sub --job-name=st-lp sweep.sbatch
echo "jobs:$ids"
