# Phase 0: infrastructure and pilot

Part of the diagnostic extensions (see [`diagnostics/README.md`](../README.md)). Phase 0 builds the shared pipeline that
EXP1 and EXP2 reuse: data inspection and alignment, ground-truth (GT) state extraction, frozen-encoder wrappers and a
feature cache, a visual and an oracle policy, attention-pooled probes and linear projection (erasure), parallel rollout
evaluation, and a go / no-go pilot with DINOv2 and R3M. Benchmark: LIBERO-Goal (10 tasks in one shared scene, 50
demonstrations per task, 128 x 128 front (`agentview`) and wrist (`eye_in_hand`) cameras).

## 1. Data and alignment

**Dataset.** LIBERO-Goal hdf5 files (10 files, 4.7 GB) from the Hugging Face mirror `yifengzhu-hf/LIBERO-datasets`, the
source of LIBERO's own `--use-huggingface` download, fetched with `huggingface_hub.snapshot_download`.

| id | task | demo length (min / mean / max) | target object |
|---|---|---|---|
| 0 | open the middle drawer of the cabinet | 116 / 140.5 / 196 | middle-drawer body (ambiguous) |
| 1 | put the bowl on the stove | 90 / 101.6 / 123 | bowl |
| 2 | put the wine bottle on top of the cabinet | 87 / 107.9 / 146 | wine bottle |
| 3 | open the top drawer and put the bowl inside | 170 / 204.2 / 299 | bowl (two-stage, ambiguous) |
| 4 | put the bowl on top of the cabinet | 86 / 101.9 / 148 | bowl |
| 5 | push the plate to the front of the stove | 115 / 152.8 / 220 | plate |
| 6 | put the cream cheese in the bowl | 85 / 107.0 / 169 | cream cheese |
| 7 | turn on the stove | 75 / 89.2 / 119 | stove knob body (ambiguous) |
| 8 | put the bowl on the plate | 79 / 93.4 / 126 | bowl |
| 9 | put the wine bottle on the rack | 138 / 176.2 / 347 | wine bottle |

The scene is the same in all tasks: movable bowl, cream cheese, wine bottle and plate (bowl and plate rotation-symmetric,
position only), and fixtures cabinet (3 drawers), stove (knob), wine rack and table. The stored state has 79 dimensions
[time, qpos (41), qvel (37)]. Task -> target map: `configs/task_object_map.json`.

**Alignment decisions** (used by EXP1 and EXP2 as well):
- **Image orientation.** Stored and online images are both in the OpenGL convention (upside down). Only a vertical flip
  is applied (`img[::-1]`, robosuite's `opencv` convention), not the 180-degree rotation many LIBERO codebases use, which
  also mirrors left / right. Dataset vs online raw images differ by ~0.7 / 255 (~58 / 255 if one is flipped). The same
  `common.orient` is used for cached features and online rendering.
- **Frame alignment.** LIBERO records the observation *after* executing `actions[t]`, so `obs[t]` shows `states[t+1]`
  (`joint_states[t] == qpos(states[t+1])` exactly; offset 0 gives a 9 mm end-effector error). GT for frame t is read from
  `states[t+1]`; the last frame (no stored state, not reproducible by a one-step replay) is dropped.
- **Policy pairing.** Frame t is paired with `actions[t+1 : t+1+K]`, the actions executed from the state shown in
  `obs[t]`, padded with the last action. (Most LIBERO code pairs `obs[t]` with `actions[t]`, one step stale.)
- **Fixture layout.** Cabinet, stove and wine-rack placements are randomized in the MJCF at reset (±1 cm) and are not in
  the state vector. For GT extraction each demo's fixture poses are parsed from its stored `model_file` and written into
  the live model (`common.apply_fixture_layout`); without this, image differences are 4-30 / 255 (0.4-1.2 with it) and
  the stove-knob GT is off by up to ~1.5 cm. Online, the layout comes from `env.reset()` under a fixed per-episode seed.
- **Demo splits** (`src/common.py`): policy seed k uses demos 10k .. 10k+9; probe-train 30-44; probe-validation 45-49.

## 2. Ground-truth attributes

| group | dims | content |
|---|---|---|
| `target_obj` | 9 | target position (3) + 6D rotation (first two rotation-matrix columns); rotation masked for symmetric targets and fixture parts |
| `other_objs` | 24 | the 4 movable objects in fixed order [bowl pos 3, cream cheese pos 3 + rot6d 6, wine bottle pos 3 + rot6d 6, plate pos 3], the task's own target masked (constant dimension across tasks) |
| `gripper` | 10 | end-effector position 3 + rot6d 6 + opening (finger1 - finger2) 1 |
| `joints` | 7 | arm joint angles |
| `articulated` | 4 | three drawer slide joints + stove knob hinge |

- **Ambiguous targets:** task 0 uses the middle-drawer body position; task 3 (two-stage) the bowl, with the top drawer
  in `articulated`; task 7 the stove-knob body position, with the knob angle in `articulated`.
- **Probes get no task input**, while `target_obj` refers to a different object per task in an identical scene, so the
  image alone cannot always identify the target (especially before motion starts); `target_obj` R² is limited by this.
- **Near-constant dimensions are excluded** (z-scoring them would turn sub-mm noise into unit-variance targets): raw std
  < 1e-3 for positions and joints, < 1e-2 (~0.6 degrees) for rotations. Excluded: the resting z of the movable objects,
  several upright rot6d components of the cheese and bottle, the bottom drawer (never opened).
- **Normalization:** z-score with statistics from demos 0-9 and 30-44, valid entries only.
- `other_objs` varies very little (±1 cm initial placements, about 1 px in the front view, unless bumped), so a low R²
  there reflects the benchmark as much as the encoder.

## 3. Encoders

| name | source | grid tokens (-> 8 x 8) | global vector |
|---|---|---|---|
| `dinov2` | HF `facebook/dinov2-base` (ViT-B/14, no registers) | final-LN patch tokens 16 x 16 | CLS |
| `r3m` | official R3M ResNet-50, `module.convnet.*` in torchvision ResNet-50 | layer4 7 x 7, bilinear | average-pooled 2048-d (equal to the official module, max difference 7e-7) |
| `clip` | open_clip `ViT-B-16` / `openai` | `ln_post`(patch tokens) 14 x 14 | `ln_post`(CLS) 768-d before projection (glob @ proj == `encode_image`) |
| `siglip` | HF `google/siglip-base-patch16-224` | post-LN patch tokens 14 x 14 | MAP-head pooler output (no CLS) |
| `vc1` | official `vc1_vitb.pth` (MAE ViT-B/16) in timm `vit_base_patch16_224` | 14 x 14 | CLS after final norm |

Preprocessing: uint8 -> [0, 1] -> bicubic resize 128 -> 224 -> clamp -> encoder mean / std (ImageNet for DINOv2, R3M,
VC-1; OpenAI-CLIP for CLIP; 0.5 / 0.5 for SigLIP). fp32 without TF32; features stored in fp16. Grids are pooled to 8 x 8
with adaptive average pooling (14 x 14 gives uneven 1-2 patch bins). Random-init references use the same architecture
with seed 0. Checkpoint URLs: `ENCODER_SOURCES` in `src/encoders.py`. **Theia** is not included: loading it requires
`trust_remote_code=True`, which was not allowed in the environment used.

## 4. Visual policy, oracle and evaluation

**Visual policy** (`src/policy.py`, ~4.7M parameters for D = 768): fixed per-channel token standardization (an
invertible affine map, so a projection applied to raw tokens is not undone) -> Linear(D, 256) + learned camera and
position embeddings -> attention pooling with 8 fixed learned queries (not task-conditioned) -> LayerNorm, flatten 2048
-> task embedding (10 x 128) -> 3 x [Linear 1024, LayerNorm, GELU, Dropout 0.1] -> 8 x 7 action chunk; 4 actions executed,
then replan. No augmentation, no proprioception. **Training** (`configs/policy_hp_frozen.json`): L1 on actions normalized
per dimension to [-1, 1], AdamW lr 1e-3, weight decay 1e-2, batch 64, 20k steps, 500 warm-up steps then cosine, gradient
clipping 1.0, on cached features. lr and steps were chosen on DINOv2 seed 0 by the held-out action L1 on demos 45-49
(best 0.1211, worst 0.1304) and used for every encoder.

**Oracle** (`src/oracle.py`): the same trunk and head on the GT groups; `mask_groups` zeroes chosen groups (masking
`gripper` zeroes 10 inputs, and masked values are ignored exactly). **Evaluation** (`src/rollout.py`): parallel LIBERO
environments in subprocesses with online encoding and a projection hook; env seed = base_seed + 1000 x task + init_idx
(base_seed 0; 1 for the seed-robustness check).

## 5. Probes and projection

**Probe** (`src/probe.py`): attention pooling with 4 learned queries whose values are the raw tokens (keys: LayerNorm +
Linear(D, 128) + position / camera embedding), the outputs averaged, then one linear layer on the per-channel-standardized
pooled vector. Its equivalent raw-space weight W = W_std diag(1 / sigma) is what gets projected out, so the frozen
probe's output becomes constant after projection (verified). Training: 4,000 steps, batch 256, AdamW lr 1e-3
(one-cycle), weight decay 1e-4, masked MSE on normalized targets, seed 0, not tuned on probe-validation. R² is per
dimension on normalized targets, averaged; per-task R² uses within-task variance and skips dimensions with within-task
std < 0.05. References: random-init encoder, predict-the-mean, an MLP probe (2 x 512 GELU head), ridge on the global
vectors of both cameras, and a shuffled-label check (`gripper`).

**Projection** (`src/projection.py`): `x <- x - Q Q^T x`, Q an orthonormal basis of W's row space from an SVD;
`project_out_random` removes a random subspace of the same rank as a control. Two pitfalls found with synthetic tests
and handled in the code: un-pivoted QR misestimates the rank (hence SVD), and re-standardizing projected channels
amplifies float32 residuals and leaks the removed information (refit R² 0.43 after projecting out the entire space);
the std of projected channels is floored at 1e-3 x the unprojected std (refit R² then -0.001). A single projection of
an SGD-trained probe can leave much linearly decodable information when targets are collinear (synthetic: refit R²
0.64 of 0.89), so it is reported together with an INLP diagnostic (repeat fit-and-project until refit R² < 0.1).

## 6. Verification results

| check | result |
|---|---|
| Environment | Python 3.10, torch 2.4.1+cu121, robosuite 1.4.1, mujoco 2.3.7; OSMesa on a CPU node: build 10.5 s, ~0.66 s per step |
| GT reconstruction (500 demos) | **0 dropped** (drop if end-effector > 2 mm, joints > 2e-3 rad, or image difference > 5 / 255 on 5 frames, both cameras); max end-effector error 0.76 mm, joints exact, image difference max 4.39 / median 1.38 (0-255) |
| Success predicate on stored final states | 498 / 500 |
| Open-loop action replay from `states[0]` (3 demos per task) | 24 / 30 = 80% (exact replay is not expected: the original playback started 5 steps earlier) |
| Encoders and cache | all five wrappers give [B, 64, D] and [B, D]; DINOv2 and R3M cached for all 500 demos, random-init versions for demos 30-49 |
| Code smoke tests (synthetic features) | training, reload, oracle masking, probes and projection pass |
| Rollout pipeline | end to end on CPU / OSMesa (smoke oracle, tasks 7 and 8: 3 / 4 successes); 2.4 env steps / s per environment |

The pilot runs (DINOv2 / R3M visual policies, oracle, probes, projection interventions) were run with the commands in
Section 8; their outputs are json files under `$SCRATCH/phase0/outputs/{pilot,probes}`, and no summary table of them is
included here.

## 7. Deviations and limitations

- LIBERO's own requirements (torch 1.11, numpy 1.22, robosuite 1.4.0, transformers 4.21) were replaced by the versions
  in `requirements.txt`; LIBERO is installed with `pip install -e . --no-deps`.
- The LIBERO config lives at `$LIBERO_CONFIG_PATH` (nothing in `~/.libero`); `TMPDIR` points to scratch because a node's
  `/tmp` was too small.
- Without a GPU, policy training, the HP grid and the probes ran on CPU (fp32); the method is unchanged.
- The design said "16 x 16 for 224 px and patch 16"; patch-16 ViTs give 14 x 14, pooled to 8 x 8.
- **The rotation threshold was raised after the first probe run.** The first DINOv2 `other_objs` probe gave pooled R² ~0,
  dominated by rot6d dimensions of resting objects with std 0.003-0.009 (per-dimension R² down to -2.4), while e.g. the
  plate and cheese x-y positions had R² 0.5-0.8. Rotations with std < 1e-2 were then masked (positions keep 1e-3); this
  affects only `other_objs`, whose probes and the oracle were retrained.
- Theia was not included (Section 3).

## 8. Code, setup and commands

Code and configs here (`phase0/`); data, caches, features, checkpoints and outputs in `$SCRATCH/phase0`. Generated
reports go to `phase0/reports/` (not tracked).

```
src/common.py      paths, task list (libero_goal order), demo splits, image orientation, env factory, fixture layout
src/gt.py          GT attribute groups, task->target map, masks, GTReader
src/encoders.py    DINOv2 / R3M / CLIP / SigLIP / VC-1 wrappers (+ '_rand' random-init), encode_images()
src/data.py        cached features / GT / action-chunk datasets, action normalisation
src/policy.py      visual policy (attention pooling, 8 fixed queries, task embedding, MLP trunk, K=8 chunk head)
src/oracle.py      oracle policy on GT state (same trunk/head), mask_groups
src/probe.py       attention-pooled linear / MLP probes, R2 metrics, ridge on global features
src/projection.py  project_out / project_out_random / TokenIntervention
src/rollout.py     parallel subprocess LIBERO evaluation, online encoding, intervention hook
src/train.py       shared training loop
scripts/           runnable steps (below)
configs/           frozen policy HPs, task -> target map, GT extraction config
```

Setup (once):
```bash
export SCRATCH=/path/to/large/storage; source phase0/env.sh   # every shell / job: caches, TMPDIR, LIBERO config -> $SCRATCH
conda create -y -p $P0/envs/p0 python=3.10 pip cmake -c conda-forge   # or set P0_ENV to an existing env
pip install -r phase0/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $LIBERO_DIR && (cd $LIBERO_DIR && git checkout 8f1084e && pip install -e . --no-deps)
# LIBERO config (no ~/.libero): $LIBERO_CONFIG_PATH/config.yaml with datasets: $P0/data/raw
python phase0/scripts/download_data.py       # LIBERO-Goal hdf5 -> $P0/data/raw/libero_goal (HF mirror)
# R3M / VC-1 checkpoints -> $P0/cache/r3m/r3m_50/model.pt, $P0/cache/vc1/vc1_vitb.pth (URLs in src/encoders.py)
```

Running: CPU jobs `sbatch [--cpus-per-task N] scripts/cpu_job.sbatch "<command>"` (OSMesa); GPU `sbatch
scripts/gpu_holder.sbatch`, then `srun --jobid=<id> --overlap bash scripts/run_pilot_gpu.sh <stage>`. Set the account and
partition in the sbatch files. All scripts run on CPU (`--device cpu`) or GPU (default when available).

Commands (run from `phase0/`):
```bash
python scripts/test_env.py                                     # environment test
python scripts/inspect_data.py                                 # data inspection -> reports/data_inspection.md
for t in $(seq 0 9); do python scripts/extract_gt_state.py --stage extract --task $t; done   # GT extraction
python scripts/extract_gt_state.py --stage normalize
python scripts/extract_gt_state.py --stage plot --task 8 --demo 0
python scripts/report_gt.py                                    # task map + GT validation
python scripts/cache_features.py --enc dinov2 [--tasks 0-9] [--demos 0-49]   # feature cache (also r3m, clip, siglip, vc1)
python scripts/cache_features.py --enc dinov2_rand --demos 30-49              # random-init reference
python scripts/cache_features.py --enc dinov2 --validate                      # cached vs online features
python scripts/train_policy.py --grid_one 1e-3,20000           # HP grid (6 configs), then:
python scripts/train_policy.py --grid_collect                  # -> configs/policy_hp_frozen.json
python scripts/train_probes.py --enc dinov2 --groups gripper --stage basic    # probes (all groups)
python scripts/train_probes.py --enc dinov2 --groups gripper --stage proj     # projection checks + INLP
python scripts/train_probes.py --enc dinov2_rand --refs_only --stage basic    # random-init reference
python scripts/train_policy.py --kind visual --enc dinov2 --seed 0 --run pilot/visual_dinov2_s0
python scripts/train_policy.py --kind oracle --seed 0 --run pilot/oracle_s0
python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --env_seed 0       # (+ --env_seed 1: seed robustness)
python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --intervene probe  --probe_run probes/dinov2 --group gripper
python scripts/eval_policy.py --run pilot/visual_dinov2_s0 --intervene random --probe_run probes/dinov2 --group gripper --rand_seed 0
python scripts/proj_offline.py --run pilot/visual_dinov2_s0 --probe_run probes/dinov2 --group gripper
python scripts/make_report.py                                  # pilot tables -> reports/pilot_tables.md
python scripts/smoke_test.py                                   # CPU smoke test on synthetic features
```

Seeds: everything uses seed 0 (`seed_all(0)`, probes, random-init encoders, random projection; eval base_seed 0, and 1
for the seed-robustness check). Configs are saved next to the outputs.
