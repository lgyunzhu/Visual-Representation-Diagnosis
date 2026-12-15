#!/bin/bash
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
sed -i 's/\r$//' render_counterfactual.sbatch sweep.sbatch train_bc.py run_sweep.py render_counterfactual.py
tail -1 ~/dl_goal.log; ls ../data/libero_goal | wc -l
G=$(sbatch --parsable render_counterfactual.sbatch)
E6="dinov2_b,clip_b16,siglip_b16,theia_b,r3m_50,vc1_b"; export PER_GPU=10
A1=$(AUG=irr4 SPECS="$E6:all:10:0,1,2:none,irrel_large" sbatch --parsable --export=ALL --job-name=e442-aug1 --dependency=afterok:$G sweep.sbatch)
A3=$(AUG=irr4 LP_CATEGORY="Objects Layout" SPECS="$E6:all:10:0,1:none" sbatch --parsable --export=ALL --job-name=e442-aug3 --dependency=afterany:$A1 sweep.sbatch)
A2=$(AUG=ctl1 AUG_REP=4 SPECS="$E6:all:10:0,1,2:none,irrel_large" sbatch --parsable --export=ALL --job-name=e442-aug2 --dependency=afterany:$A3 sweep.sbatch)
scontrol update jobid=66382424 dependency=afterany:$A2; scontrol release 66382424 66382425
echo "G=$G A1=$A1 A3=$A3 A2=$A2"; squeue -h -u $USER -o "%i %j %T %M %R"
