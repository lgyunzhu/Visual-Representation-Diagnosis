#!/bin/bash
# Sequential GPU work (one CUDA process at a time: the GPU is Exclusive_Process).
source "${REPO:?run: source phase0/env.sh first}"/exp1/env.sh
P=$SCRATCH/phase0/exp1/outputs/policies
waitfor() { for r in "$@"; do until [ -f $P/$r/ckpt.pt ]; do sleep 30; done; done; }
runs() { local o=""; for t in "$@"; do for s in 0 1 2; do o="$o,${t}_s$s"; done; done; echo ${o:1}; }
# wait for the render chain
until grep -q "done probe10" $SCRATCH/phase0/exp1/logs/render_all.log; do sleep 30; done
python scripts/retarget.py --R 10
python scripts/retarget.py --R 0
touch $SCRATCH/phase0/exp1/logs/retarget.done
R1=$(runs B0 R A10); waitfor ${R1//,/ }
python scripts/eval_z.py --out main --runs $R1 --conds std,un6,nd6
R2=$(runs E1noise E2wrong E3app E3holdout E5rt E5ctrl); waitfor ${R2//,/ }
python scripts/eval_z.py --out variants --runs $R2 --conds std,un6,nd6
R3=$(runs A2 A6); waitfor ${R3//,/ }
python scripts/eval_z.py --out dose_main --runs $R3 --conds std,un6,nd6
python scripts/eval_z.py --out holdout --runs $(runs R A10 E3holdout E3app) --conds "un6@bowl+plate,un6@cheese+bottle"
until [ -f $SCRATCH/phase0/exp1/outputs/erasers/dinov2/rand2.pt ]; do sleep 30; done
python scripts/eval_z.py --out erase --runs $(runs B0 R A10 E5rt) --conds std --inits 0-9 --erase bowl,cheese,bottle,plate,gripper,rand1,rand2
python scripts/eval_z.py --out dose_extra --runs $(runs B0 R A2 A6 A10) --conds un3,un10,un15,nd3,nd10 --inits 0-9
touch $SCRATCH/phase0/exp1/logs/pipeline.done
