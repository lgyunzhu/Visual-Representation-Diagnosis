#!/bin/bash
cd /scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442
sed -i 's/\r$//' cmd.sbatch
T1=turn_on_the_stove; T2=put_the_bowl_on_top_of_the_cabinet
mk() { echo "RUN_TAG=_vid$1 SAVE_VIDEO=$2 PERTURB=none python train_bc.py $3 $4 10 $5 0 > logs/vid_$1_$3_$4.log 2>&1"; }
# videos first (short): LIBERO-plus Objects Layout (all variants) and standard LIBERO (8 eps), DINOv2 vs R3M
V1=$(LP_CATEGORY="Objects Layout" CMDS="$(mk lp 60 dinov2_b $T1 1); $(mk lp 60 r3m_50 $T1 1); $(mk lp 60 dinov2_b $T2 1); $(mk lp 60 r3m_50 $T2 1)" sbatch --parsable --export=ALL --job-name=e442-vidlp cmd.sbatch)
V2=$(CMDS="$(mk std 8 dinov2_b $T1 8); $(mk std 8 r3m_50 $T1 8); $(mk std 8 dinov2_b $T2 8); $(mk std 8 r3m_50 $T2 8)" sbatch --parsable --export=ALL --job-name=e442-vidstd --dependency=afterany:$V1 cmd.sbatch)
E6="dinov2_b,clip_b16,siglip_b16,theia_b,r3m_50,vc1_b"
export PER_GPU=10 LP_CATEGORY="Objects Layout"
S1=$(SPECS="$E6:all:10:2,3:none,tinlpP_irrel" sbatch --parsable --export=ALL --job-name=e442-lp3 --dependency=afterany:$V2 sweep.sbatch)
S2=$(SPECS="$E6:all:10:2,3:trandP_irrel" sbatch --parsable --export=ALL --job-name=e442-lp4 --dependency=afterany:$S1 sweep.sbatch)
echo "V1=$V1 V2=$V2 S1=$S1 S2=$S2"; squeue -h -u $USER -o "%i %j %T %M %R"
