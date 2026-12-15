#!/bin/bash
# Phase 1: counterfactual augmentation on LIBERO-Object / LIBERO-10 / LIBERO-Spatial with DINOv2, CLIP, R3M.
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
E3="dinov2_b,clip_b16,r3m_50"; export PER_GPU=10; unset LP_CATEGORY AUG AUG_REP
dep=""; ids=""
sub() { local id; id=$(sbatch --parsable --export=ALL $dep "$@"); dep="--dependency=afterany:$id"; ids="$ids $id"; }
for su in libero_object libero_10 libero_spatial; do E442_SUITE=$su ENCS=$E3 sub --job-name=prep-$su prep_suite.sbatch; done
for su in libero_object libero_10 libero_spatial; do
  export E442_SUITE=$su
  SPECS="$E3:all:10:0,1,2:none,irrel_large" sub --job-name=p1-$su-base sweep.sbatch
  AUG=irr4 SPECS="$E3:all:10:0,1,2:none,irrel_large" sub --job-name=p1-$su-irr4 sweep.sbatch
  AUG=ctl1 AUG_REP=4 SPECS="$E3:all:10:0,1,2:none,irrel_large" sub --job-name=p1-$su-ctl sweep.sbatch
  LP_CATEGORY="Objects Layout" SPECS="$E3:all:10:0,1:none" sub --job-name=p1-$su-lpbase sweep.sbatch
  AUG=irr4 LP_CATEGORY="Objects Layout" SPECS="$E3:all:10:0,1:none" sub --job-name=p1-$su-lpirr4 sweep.sbatch
  AUG=ctl1 AUG_REP=4 LP_CATEGORY="Objects Layout" SPECS="$E3:all:10:0,1:none" sub --job-name=p1-$su-lpctl sweep.sbatch
done
echo "jobs:$ids"; squeue -h -u $USER -o "%i %j %T %R" | head -30
