#!/bin/bash
# INLP dose-response: remove N rounds (~3 dirs each) of probe directions vs the same number of random directions.
# N in {5,10,20,45}; N=30 already exists from iral (inlp_*/rand_*). Attributes: target object, end effector.
# Job A: DINOv2 + CLIP. Job B (runs after A): SigLIP + Theia. run_sweep skips finished runs, so resubmitting continues.
sed -i 's/\r$//' sweep.sbatch
P="inlp5_target,rand5_target,inlp10_target,rand10_target,inlp20_target,rand20_target,inlp45_target,rand45_target,inlp5_eef,rand5_eef,inlp10_eef,rand10_eef,inlp20_eef,rand20_eef,inlp45_eef,rand45_eef"
export PER_GPU=12
A=$(SPECS="dinov2_b,clip_b16:all:10:0,1,2:$P" sbatch --parsable --export=ALL --job-name=e442-doseA sweep.sbatch)
B=$(SPECS="siglip_b16,theia_b:all:10:0,1,2:$P" sbatch --parsable --export=ALL --job-name=e442-doseB --dependency=afterany:$A sweep.sbatch)
echo "A=$A B=$B"
squeue -h -u $USER -o "%i %j %T %M %R"
