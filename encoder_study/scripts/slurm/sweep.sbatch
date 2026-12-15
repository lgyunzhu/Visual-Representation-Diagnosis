#!/bin/bash
# usage: PER_GPU=12 SPECS="spec1 spec2" sbatch --export=ALL sweep.sbatch
#SBATCH --job-name=e442-sweep
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=07:55:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
echo "node $(hostname)  gpu $CUDA_VISIBLE_DEVICES  start $(date)"
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader
module load python3.10-anaconda   # venv's base interpreter

# ---- stage everything on node-local /tmp: scratch is a network FS that is very slow for many small files ----
T=/tmp/e442_${SLURM_JOB_ID:?}
mkdir -p $T/libero_cfg $T/data; df -h /tmp | tail -1
t0=$(date +%s)
tar xf $S/venv_local.tar -C $T          # -> $T/venv
tar xf $S/libero_code.tar -C $T         # -> $T/LIBERO
LIBDIR=LIBERO
if [ -n "$LP_CATEGORY" ]; then   # LIBERO-plus robustness eval: the fork replaces vanilla LIBERO (same package name)
  tar xf $S/libero_plus_code.tar -C $T; LIBDIR=LIBERO-plus
  sed -i 's/torch.load(init_states_path)/torch.load(init_states_path, weights_only=False)/' $T/LIBERO-plus/libero/libero/benchmark/__init__.py
  echo "LIBERO-plus staged, category: $LP_CATEGORY"
fi
tar xf $S/hf_cache.tar -C $T            # -> $T/hf
tar xf $S/feat_states.tar -C $T/data    # -> $T/data/{features,states_goal}
for x in $S/feat_extra_*.tar; do [ -f "$x" ] && tar xf "$x" -C $T/data; done   # extra encoders -> $T/data/features/<enc>
[ -f $S/ckpt_e442.tar ] && tar xf $S/ckpt_e442.tar -C $T                     # -> $T/ckpt (R3M, VC-1 weights)
for x in $S/aug_feats*.tar; do [ -f "$x" ] && tar xf "$x" -C $T/data; done   # -> $T/data/aug/<enc>/<task>_<name>.npz (all suites)
if [ -f $S/pert_data.tar ]; then   # perturbed re-renders + their features (for inlpP/randP); R3M/VC-1 feats come from probe_out
  tar xf $S/pert_data.tar -C $T/data; rm -f $T/data/pert/feat_r3m_50_* $T/data/pert/feat_vc1_b_*
  cp $S/eecs442/probe_out/feat_r3m_50_* $S/eecs442/probe_out/feat_vc1_b_* $T/data/pert/; echo "pert feats: $(ls $T/data/pert | grep -c feat_)"
fi
echo "$T/$LIBDIR" > $(ls -d $T/venv/lib/python3.10/site-packages)/libero_root.pth
[ "$LIBDIR" = LIBERO-plus ] && echo "$T/LIBERO-plus/_deps" >> $(ls -d $T/venv/lib/python3.10/site-packages)/libero_root.pth   # scikit-image etc.
cat > $T/libero_cfg/config.yaml <<EOF
benchmark_root: $T/$LIBDIR/libero/libero
bddl_files: $T/$LIBDIR/libero/libero/bddl_files
init_states: $T/$LIBDIR/libero/libero/init_files
datasets: $T/data
assets: $T/$LIBDIR/libero/libero/assets
EOF
echo "staged in $(( $(date +%s) - t0 ))s: $(du -sh $T | cut -f1)"
# results + per-run logs live on node-local $T and are packed into ONE tar on scratch at exit (class-wide scratch file quota)
export E442_RUNS=$T/runs E442_LOGS=$T/logs; mkdir -p $E442_RUNS $E442_LOGS
cleanup() {
  echo quit | nvidia-cuda-mps-control
  if [ -n "$(ls $T/runs $T/logs 2>/dev/null)" ]; then   # also keep per-run logs when every run failed
    mkdir -p $S/eecs442/out; tar cf $S/eecs442/out/job_${SLURM_JOB_ID}.tar -C $T runs logs && ls $T/runs >> $S/eecs442/runs_done.txt
    echo "packed $(ls $T/runs | wc -l) runs -> out/job_${SLURM_JOB_ID}.tar"
  fi
  rm -rf "/tmp/e442_${SLURM_JOB_ID:?}"; echo "cleaned up"; }
trap cleanup EXIT

export VIRTUAL_ENV=$T/venv PATH=$T/venv/bin:$PATH LIBERO_CONFIG_PATH=$T/libero_cfg HF_HOME=$T/hf HF_HUB_OFFLINE=1 E442_DATA=$T/data E442_CKPT=$T/ckpt
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
which python; python -c "import torch, libero; print(torch.__version__, torch.cuda.is_available(), libero.__file__)"

# ---- Great Lakes GPUs are EXCLUSIVE_PROCESS: MPS lets our many eval processes share the GPU ----
export CUDA_MPS_PIPE_DIRECTORY=$T/mps_pipe CUDA_MPS_LOG_DIRECTORY=$T/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo "MPS started"

cd $S/eecs442      # code + runs/ + logs/ stay on scratch
python run_sweep.py ${PER_GPU:-12} 0 $SPECS
echo "end $(date)"
