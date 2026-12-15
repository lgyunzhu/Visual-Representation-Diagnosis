#!/bin/bash
source "${REPO:?run: source phase0/env.sh first}"/exp1/env.sh
L=$SCRATCH/phase0/exp1/logs/followups; mkdir -p $L
echo "$(date +%H:%M) start dose_e1"
python scripts/eval_z.py --out dose_extra --runs E1noise_s0,E1noise_s1,E1noise_s2,R_s0,R_s1,R_s2,A6_s0,A6_s1,A6_s2,A10_s0,A10_s1,A10_s2 --conds un10,un15 --inits 0-9 > $L/dose_e1.log 2>&1 && echo "$(date +%H:%M) done dose_e1"
python scripts/eval_z.py --out trace --runs B0_s0,B0_s1,B0_s2,R_s0,R_s1,R_s2,A10_s0,A10_s1,A10_s2,E5rt_s0,E5rt_s1,E5rt_s2,E5ctrl_s0,E5ctrl_s1,E5ctrl_s2 --conds std,nd6 --inits 0-9 > $L/trace.log 2>&1 && echo "$(date +%H:%M) done trace"
P=$SCRATCH/phase0/exp1/outputs/policies
for s in 0 1 2; do until [ -f $P/B0rr_s$s/ckpt.pt ]; do sleep 30; done; done
python scripts/eval_z.py --out b0rr --runs B0rr_s0,B0rr_s1,B0rr_s2 --conds std,un6 > $L/b0rr.log 2>&1 && echo "$(date +%H:%M) done b0rr"
echo ALLDONE
