#!/bin/bash
# One-time post-install steps on Great Lakes: LIBERO config + import path, CRLF fixes, sanity checks.
S=/scratch/eecs442f26_class_root/eecs442f26_class/liuyiduo
cd $S/eecs442
sed -i 's/\r$//' activate_env.sh sweep.sbatch
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<EOF
benchmark_root: $S/eecs442/LIBERO/libero/libero
bddl_files: $S/eecs442/LIBERO/libero/libero/bddl_files
init_states: $S/eecs442/LIBERO/libero/libero/init_files
datasets: $S/data/datasets/libero
assets: $S/eecs442/LIBERO/libero/libero/assets
EOF
echo "$S/eecs442/LIBERO" > $S/envs/eecs442/lib/python3.10/site-packages/libero_root.pth
echo "--- checks"
grep -c E442_DATA common.py
grep -c "_m = re.match" train_bc.py
grep -n weights_only LIBERO/libero/libero/benchmark/__init__.py
source activate_env.sh
python -c "import libero; from libero.libero import benchmark; print('libero ok', len(benchmark.get_benchmark_dict()))"
echo POST_SETUP_DONE
