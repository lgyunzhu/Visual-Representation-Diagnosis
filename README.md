# Visual Representation Diagnosis

Code for the EECS 442 project *What Should a Visual Representation Encode for Robot Learning?*
Frozen visual encoders + behavior cloning (BC) policies on LIBERO-Goal.

## Setup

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
