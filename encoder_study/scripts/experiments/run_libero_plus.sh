#!/bin/bash
# LIBERO-plus "Objects Layout" (distractors + target displacement), LIBERO-Goal: baseline vs train-time irrelevant-info removal (+ random control)
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
sed -i 's/\r$//' sweep.sbatch train_bc.py run_sweep.py
E6="dinov2_b,clip_b16,siglip_b16,theia_b,r3m_50,vc1_b"
export PER_GPU=10 LP_CATEGORY="Objects Layout"
P1=$(SPECS="$E6:all:10:0,1:none,tinlpP_irrel" sbatch --parsable --export=ALL --job-name=e442-lp1 sweep.sbatch)
P2=$(SPECS="$E6:all:10:0,1:trandP_irrel" sbatch --parsable --export=ALL --job-name=e442-lp2 --dependency=afterany:$P1 sweep.sbatch)
echo "P1=$P1 P2=$P2"; squeue -h -u $USER -o "%i %j %T %M %R"
