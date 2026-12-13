#!/bin/bash
# CPU-only probes on Great Lakes (standard partition): CV ridge probes on demo features for all 6 encoders,
# encode the perturbed renders with R3M / VC-1, then the perturbed-object probe for all 6 encoders.
#SBATCH --job-name=e442-probe
#SBATCH --account=eecs442f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo/eecs442/logs/slurm-%j.out
set -e
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
module load python3.10-anaconda
T=/tmp/e442p_${SLURM_JOB_ID:?}; mkdir -p $T/data; t0=$(date +%s)
cleanup() { rm -rf "/tmp/e442p_${SLURM_JOB_ID:?}"; echo "cleaned up"; }
trap cleanup EXIT
tar xf $S/venv_local.tar -C $T; tar xf $S/hf_cache.tar -C $T; tar xf $S/ckpt_e442.tar -C $T
tar xf $S/feat_states.tar -C $T/data; tar xf $S/feat_extra_r3m_vc1.tar -C $T/data; tar xf $S/pert_data.tar -C $T/data
rm -f $T/data/pert/feat_r3m_50_* $T/data/pert/feat_vc1_b_*     # partial outputs from the interrupted iral run: recompute
echo "staged in $(( $(date +%s) - t0 ))s"
export VIRTUAL_ENV=$T/venv PATH=$T/venv/bin:$PATH HF_HOME=$T/hf HF_HUB_OFFLINE=1 E442_DATA=$T/data E442_CKPT=$T/ckpt
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
cd $S/eecs442
OUTD=$S/eecs442/probe_out; mkdir -p $OUTD
OMP_NUM_THREADS=16 ENC_THREADS=16 python probe_perturbed.py encode r3m_50 > logs/gl_pert_enc_r3m_50.log 2>&1 &
OMP_NUM_THREADS=16 ENC_THREADS=16 python probe_perturbed.py encode vc1_b > logs/gl_pert_enc_vc1_b.log 2>&1 &
wait
echo "encoded $(date)"
OMP_NUM_THREADS=32 python probe.py > $OUTD/probe_cv6.txt 2>&1
cp $T/data/features/probe_results_cv.csv $OUTD/probe_results_cv6.csv
OMP_NUM_THREADS=32 python probe_perturbed.py probe > $OUTD/pert_probe6.txt 2>&1
cp $T/data/pert/probe_perturbed.csv $OUTD/probe_perturbed6.csv
cp $T/data/pert/feat_r3m_50_* $T/data/pert/feat_vc1_b_* $OUTD/ 2>/dev/null || true
echo "PROBE_DONE $(date)"
