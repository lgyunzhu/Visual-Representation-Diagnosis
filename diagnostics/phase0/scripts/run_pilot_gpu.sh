#!/bin/bash
# Step 10 pilot pipeline on one GPU (run inside the L40s allocation, e.g.
#   srun --jobid=<holder> --overlap bash $REPO/phase0/scripts/run_pilot_gpu.sh <stage>
# Stages can be run independently; every stage writes to $P0/outputs and logs to $P0/logs/pilot_<stage>.log
source "${REPO:?run: source phase0/env.sh first}"/phase0/env.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd $REPO/phase0
stage=$1
log=$P0/logs/pilot_${stage}.log
exec >> $log 2>&1
echo "=== stage $stage start $(date) host $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
case $stage in
  env)      nvidia-smi; python --version; python scripts/test_env.py ;;
  check1)   for e in dinov2 r3m; do python scripts/cache_features.py --enc $e --validate; done ;;
  probes)   python scripts/train_probes.py --enc dinov2
            python scripts/train_probes.py --enc r3m ;;
  proberef) python scripts/train_probes.py --enc dinov2_rand --refs_only
            python scripts/train_probes.py --enc r3m_rand --refs_only ;;
  grid)     python scripts/train_policy.py --grid ;;
  visual)   for e in dinov2 r3m; do python scripts/train_policy.py --kind visual --enc $e --seed 0 --run pilot/visual_${e}_s0 --eval; done ;;
  oracle)   python scripts/train_policy.py --kind oracle --seed 0 --run pilot/oracle_s0 --eval ;;
  noise)    python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --env_seed 1 --no_videos ;;
  proj)     python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --intervene probe  --probe_run probes/dinov2 --group gripper --no_videos
            python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --intervene random --probe_run probes/dinov2 --group gripper --rand_seed 0 --no_videos ;;
  *) echo "unknown stage"; exit 1 ;;
esac
echo "=== stage $stage end $(date) rc=$?"
