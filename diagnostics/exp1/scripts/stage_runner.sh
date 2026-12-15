#!/bin/bash
# usage: stage_runner.sh NAME ; claims stages from stages.txt in order (mkdir lock), runs each eval.
source "${REPO:?run: source phase0/env.sh first}"/exp1/env.sh
L=$SCRATCH/phase0/exp1/logs/stages; mkdir -p $L
while IFS='|' read -r st args; do
  [ -z "$st" ] && continue
  mkdir $L/$st.lock 2>/dev/null || continue
  echo "[$1] $(date +%H:%M) start $st"
  python scripts/eval_z.py $args > $L/$st.log 2>&1 && touch $L/$st.done || echo "[$1] $st FAILED"
  echo "[$1] $(date +%H:%M) end $st"
done < scripts/stages.txt
echo "[$1] queue empty"
