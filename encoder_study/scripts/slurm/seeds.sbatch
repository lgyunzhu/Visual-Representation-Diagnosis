#!/bin/bash
# Strong-setting extra seeds (single-task, 224px, cls+patch-mean, live re-renders, no proprio), same as the RunPod runs.
# usage: JOBS=<jobfile> PAR=8 sbatch seeds.sbatch      (ALL outputs go to $HOME/e442s: class scratch file quota is full)
#SBATCH --job-name=e442-seeds
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=07:55:00
#SBATCH --output=/home/liuyiduo/e442s/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo; H=$HOME/e442s
echo "node $(hostname) start $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
module load python3.10-anaconda
T=/tmp/e442s_${SLURM_JOB_ID:?}; mkdir -p $T/libero_cfg $T/data $T/runs $T/logs; t0=$(date +%s)
tar xf $S/venv_local.tar -C $T; tar xf $S/libero_code.tar -C $T; tar xf $S/hf_cache.tar -C $T
tar xf $S/feat_states.tar -C $T/data; tar xf $S/feat_extra_r3m_vc1.tar -C $T/data; tar xf $S/ckpt_e442.tar -C $T
mkdir -p $T/data/libero_goal && ln -sf $S/data/libero_goal/*.hdf5 $T/data/libero_goal/   # demos (re-renders need them)
[ -f $H/rr224pm.tar ] && tar xf $H/rr224pm.tar -C $T/data      # -> aug/<enc>/<task>_rr.npz with cls + patch mean
[ -f $H/pert224.tar ] && tar xf $H/pert224.tar -C $T/data      # -> pert/<task>.npz + feat_<enc>_<task>.npz
echo "$T/LIBERO" > $(ls -d $T/venv/lib/python3.10/site-packages)/libero_root.pth
cat > $T/libero_cfg/config.yaml <<YAML
benchmark_root: $T/LIBERO/libero/libero
bddl_files: $T/LIBERO/libero/libero/bddl_files
init_states: $T/LIBERO/libero/libero/init_files
datasets: $T/data
assets: $T/LIBERO/libero/libero/assets
YAML
cp -r $H/code $T/code; echo "staged in $(( $(date +%s) - t0 ))s: $(du -sh $T | cut -f1)"
save() { mkdir -p $H/runs $H/joblogs; for r in $T/runs/*/; do [ -f $r/result.json ] && cp -r $r $H/runs/; done
         tar czf $H/joblogs/logs_${SLURM_JOB_ID}.tgz -C $T logs 2>/dev/null; echo "saved $(ls $H/runs | wc -l) runs total"; }
cleanup() { echo quit | nvidia-cuda-mps-control; save; rm -rf "$T"; echo cleaned; }
trap cleanup EXIT
export VIRTUAL_ENV=$T/venv PATH=$T/venv/bin:$PATH LIBERO_CONFIG_PATH=$T/libero_cfg HF_HOME=$T/hf HF_HUB_OFFLINE=1 E442_DATA=$T/data E442_CKPT=$T/ckpt
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True E442_RUNS=$T/runs E442_LOGS=$T/logs
export CUDA_MPS_PIPE_DIRECTORY=$T/mps_pipe CUDA_MPS_LOG_DIRECTORY=$T/mps_log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo "MPS started"
cd $T/code; export E442_RES=224
NT=$(python -c "from common import TASKS; print(len(TASKS))"); E3=dinov2_b,clip_b16,r3m_50
if [ ! -f $H/rr224pm.tar ]; then   # live re-render of every frame of all 50 demos (no object changes), encode cls + patch mean
  export AUG_TMP=$T/augimg AUG_OUT=$T/rr_out/aug AUG_ENCS=$E3 AUG_STRIDE=1 AUG_ND=50
  python -c "from common import TASKS; print(*TASKS, sep=chr(10))" | xargs -P 10 -I{} sh -c 'python render_counterfactual.py render {} rr 1 0 > $E442_LOGS/rr_render_{}.log 2>&1'
  python render_counterfactual.py encode rr > $E442_LOGS/rr_encode.log 2>&1; rm -rf $T/augimg
  n=$(ls $T/rr_out/aug/*/*_rr.npz 2>/dev/null | wc -l); echo "rr files: $n"
  python -c "import numpy as np,glob,sys; f=glob.glob('$T/rr_out/aug/*/*_rr.npz'); sys.exit(0 if f and all('agent_pm' in np.load(x).files for x in f) else 1)" && [ "$n" -eq $((3*NT)) ] || { echo "RR_PREP_FAILED"; tail -5 $E442_LOGS/rr_render_*.log $E442_LOGS/rr_encode.log; exit 1; }
  tar cf $H/rr224pm.tar -C $T/rr_out aug && tar xf $H/rr224pm.tar -C $T/data && echo "RR_DONE $(date)"
fi
if [ ! -f $H/pert224.tar ]; then   # re-renders with the unneeded objects displaced (for inlpP/randP), encode cls + patch mean
  python -c "from common import TASKS; print(*TASKS, sep=chr(10))" | xargs -P 5 -I{} python -c "import os, probe_perturbed as pp; os.environ['CUDA_VISIBLE_DEVICES']='0'; pp.render_task('{}')" > $E442_LOGS/pert_render.log 2>&1
  python encode_counterfactual.py $E3 > $E442_LOGS/pert_encode.log 2>&1
  n=$(ls $T/data/pert/feat_*.npz 2>/dev/null | wc -l); echo "pert feat files: $n"
  [ "$n" -eq $((3*NT)) ] || { echo "PERT_PREP_FAILED"; grep -m3 -A3 Error $E442_LOGS/pert_render.log; tail -5 $E442_LOGS/pert_encode.log; exit 1; }
  tar cf $H/pert224.tar -C $T/data pert && echo "PERT_DONE $(date)"
fi
python -c "import numpy as np,glob; f=sorted(glob.glob('$T/data/aug/dinov2_b/*_rr.npz'))[0]; print('rr keys', list(np.load(f).keys()))"
export MT=0 RR=1 PM=1 PROPRIO=0 SD_FLOOR=0.1
run1() { set -- $1; tag=$1; pert=$2; en=$3; tk=$4; n=$5; s=$6; name=${en}${tag}_${tk}_d50_s${s}
  [ -f $HOME/e442s/runs/$name/result.json ] && return
  PERTURB=$pert RUN_TAG=$tag timeout 3h python train_bc.py $en $tk 50 $n $s > $E442_LOGS/$name.log 2>&1 && cp -r $E442_RUNS/$name $HOME/e442s/runs/ ; }
export -f run1; mkdir -p $H/runs
cat $H/$JOBS | xargs -P ${PAR:-8} -I{} bash -c 'run1 "{}"'
echo "JOBS_DONE $JOBS $(date)"
