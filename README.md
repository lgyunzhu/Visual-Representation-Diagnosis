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

## Diagnostic extensions (Yunzhu Deng)

Three self-contained parts that ask *why* policies ignore features the task needs. They do not depend on the
root-level code and have their own environment, configs and decision logs.

| Folder | What it is |
|---|---|
| `phase0/` | Phase 0: ground-truth extraction, feature cache, policy, probes, projection, oracle, rollout evaluation; DINOv2 and R3M pilot |
| `exp2/` | EXP2: which inputs make a policy follow a moved object (state-based policies) |
| `exp1/` | EXP1: what makes counterfactual augmentation work (frozen DINOv2 + MLP), with controls for re-rendering, noise, wrong labels and retargeted demos |

Setup: see `phase0/requirements.txt` (versions differ from the root `requirements.txt`, e.g. `transformers`).
Findings, naming notes and limitations: see `EXTENSIONS.md`. Each part is documented in one `README.md`.
