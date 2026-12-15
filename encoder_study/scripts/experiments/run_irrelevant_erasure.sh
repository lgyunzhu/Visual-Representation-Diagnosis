#!/bin/bash
# Irrelevant-info removal fit on perturbed re-renders (inlpP), eval-time vs train-time, under large irrelevant-object shifts.
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
mkdir -p runs_inlpP_lam1 && mv runs/*inlpP* runs_inlpP_lam1/ 2>/dev/null; echo "archived $(ls runs_inlpP_lam1 | wc -l) lam=1 inlpP runs"
sed -i 's/\r$//' sweep.sbatch train_bc.py
E6="dinov2_b,clip_b16,siglip_b16,theia_b,r3m_50,vc1_b"
export PER_GPU=10
L1=$(SPECS="$E6:all:10:0,1,2:inlpP_irrel,inlpP_irrel+irrel_large,tinlpP_irrel+irrel_large" sbatch --parsable --export=ALL --job-name=e442-irrL1 sweep.sbatch)
L2=$(SPECS="$E6:all:10:0,1,2:tinlpP_irrel,trandP_irrel+irrel_large" sbatch --parsable --export=ALL --job-name=e442-irrL2 --dependency=afterany:$L1 sweep.sbatch)
echo "L1=$L1 L2=$L2"; squeue -h -u $USER -o "%i %j %T %M %R"
