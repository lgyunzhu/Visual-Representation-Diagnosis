#!/bin/bash
# R3M + VC-1: same experiments as the other 4 encoders (minus the uninformative single-pass proj_*).
# Job E: baselines (5 seeds), jitter perturbations, INLP/random auto (~30 rounds). Job F (after E): dose curve.
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
sed -i 's/\r$//' sweep.sbatch
E2="r3m_50,vc1_b"
J="target_jitter,other_jitter,other_large"
I="irrel_jitter,irrel_large,inlp_target,rand_target,inlp_eef,rand_eef,inlp_irrel,rand_irrel"
D="inlp5_target,rand5_target,inlp10_target,rand10_target,inlp20_target,rand20_target,inlp45_target,rand45_target,inlp5_eef,rand5_eef,inlp10_eef,rand10_eef,inlp20_eef,rand20_eef,inlp45_eef,rand45_eef"
export PER_GPU=10
E=$(SPECS="$E2:all:10:0,1,2,3,4 $E2:all:10:0,1,2,3,4:$J $E2:all:10:0,1,2:$I" sbatch --parsable --export=ALL --job-name=e442-newE sweep.sbatch)
F=$(SPECS="$E2:all:10:0,1,2:$D" sbatch --parsable --export=ALL --job-name=e442-newF --dependency=afterany:$E sweep.sbatch)
echo "E=$E F=$F"; squeue -h -u $USER -o "%i %j %T %M %R"
