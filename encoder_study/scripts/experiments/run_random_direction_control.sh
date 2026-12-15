#!/bin/bash
# Control for the corrected "used" test: eval-time removal of as many random directions as inlpP_irrel removed.
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
E6="dinov2_b,clip_b16,siglip_b16,theia_b,r3m_50,vc1_b"
export PER_GPU=10; unset LP_CATEGORY
Q=$(SPECS="$E6:all:10:0,1,2:randP_irrel" sbatch --parsable --export=ALL --job-name=e442-randP --dependency=afterany:66340943 sweep.sbatch)
echo "Q=$Q"; grep -L SWEEP logs/run_theia_b_p-*inlpP*cream* 2>/dev/null | head -2; tail -3 logs/run_theia_b_p-inlpP_irrel+irrel_large_put_the_cream_cheese_in_the_bowl_d10_s0.log
squeue -h -u $USER -o "%i %j %T %M %R"
