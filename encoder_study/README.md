# Encoder study: pilot and single-task experiments (Yiduo Liu)

Part of the EECS 442 project (see the top-level [README](../README.md)). Frozen visual encoders (DINOv2, CLIP, SigLIP,
R3M, VC-1, Theia) + behavior-cloning (BC) policies on LIBERO-Goal: probes, INLP erasure with a rank-matched random
control, counterfactual augmentation and LIBERO-Plus evaluation. These are the *pilot* and *single-task* settings of
the report (Table 2, the erasure tests, App. on augmentation and LIBERO-Plus).

## Setup

All commands are run from this folder (`encoder_study/`).

```bash
pip install -r requirements.txt
```
LIBERO / LIBERO-Plus installation and Great Lakes (Slurm) environment scripts are in `scripts/setup/`.

## Code structure

| File | Purpose |
|---|---|
| `common.py` | Tasks, encoder definitions, shared paths |
| `replay_states.py` | Replay demo states to get per-frame object / robot ground truth |
| `extract_features.py` | Frozen-encoder features for every demo frame |
| `train_bc.py` | Train and evaluate a BC policy on frozen features |
| `run_sweep.py` | Run many `train_bc.py` jobs across GPUs |
| `probe.py`, `probe_perturbed.py` | Linear (ridge) probes: is the information decodable? |
| `render_counterfactual.py`, `encode_counterfactual.py` | Counterfactual augmentation: re-render demos with task-irrelevant objects moved, then encode |
| `aggregate_results.py`, `plot_dose_response.py` | Result tables and the erasure dose-response plot |
| `tools/` | Sanity checks and small helpers |
| `scripts/slurm/` | Slurm job files |
| `scripts/experiments/` | Launch scripts for each experiment |

## Usage

```bash
python extract_features.py dinov2_b,clip_b16
python train_bc.py <encoder> <task> <n_demos> <n_eval_episodes> [seed]
python run_sweep.py <per_gpu> <gpus> "<encoders>:<tasks|all>:<n_demos>:<seeds>"
```
