#!/bin/bash
# Follow-up batch (second-round instructions). Runs on the login node and launches steps into an EXP2 holder job (job id as first argument).
J=${1:?usage: run_followups.sh <holder job id>}; R=$SCRATCH/phase0/activation; LD=$R/logs
cd $REPO/exp2
# 1) B1 rendering, 7 tasks in parallel (CPU, OSMesa)
scripts/run_in_holder.sh $J 7 b1_render "for t in 1 2 4 5 6 8 9; do python scripts/b1_frames.py --task \$t --n 2000 > $LD/b1_render_\$t.log 2>&1 & done; wait"
# 2) GPU: DINOv2 encoding + B2 decoders (background), 3) CPU: evaluations
( scripts/run_in_holder.sh $J 1 b1_encode "python -u scripts/b1_frames.py --encode" && \
  scripts/run_in_holder.sh $J 1 b2 "python -u scripts/b2_decoders.py" ) &
scripts/run_in_holder.sh $J 7 eval_confirm "python -u scripts/eval.py --arms A0,A1,A2 --seeds 0,1,2 --conds std,nd6,nd3,nd10,un6 --inits 30-49 --workers 7 --threads 1 --out confirm"
scripts/run_in_holder.sh $J 7 eval_bias "python -u scripts/eval.py --arms A2 --seeds 0,1,2 --conds nd6 --noise 1,2,4 --noise_kind bias --inits 0-29 --workers 7 --threads 1 --out noise_bias"
scripts/run_in_holder.sh $J 7 eval_split "python -u scripts/eval.py --arms A2p,A2g --seeds 0,1,2 --conds std,nd6,nd10 --inits 0-29 --workers 7 --threads 1 --out main"
wait
echo "ALL DONE $(date)" > $LD/followups_done.txt
