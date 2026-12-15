# Diagnostic extensions: Phase 0, EXP1 and EXP2 (Yunzhu Deng)

Part of the EECS 442 project *What Should a Visual Representation Encode for Robot Learning?* (see the top-level [README](../README.md)).
This document covers the code in [`phase0/`](phase0/), [`exp1/`](exp1/) and [`exp2/`](exp2/).

A robot policy does not see raw pixels. A frozen pretrained encoder turns each camera image into a feature
vector `z`, and the policy picks actions from `z` alone. When such a policy fails, is it because the encoder
never captured what the task needs, or because the policy never reads it?

For every (task, scene attribute) pair we ask three questions:

| Question | How we test it |
|---|---|
| **Needed?** Does the task require this attribute? | Task definition, checked with an oracle policy that gets the true simulator state |
| **Decodable?** Is it in `z`? | Linear probe from `z` to the attribute (R², error in cm) |
| **Used?** Does the policy rely on it? | Erase the attribute from `z` (LEACE), compare with erasing a random direction of the same rank |

Each cell then gets a label: working as intended, **Form 1** (needed, in `z`, ignored), **Form 2** (needed, missing
from `z`), wrongly used, or correctly ignored. Benchmark: LIBERO-Goal (10 tasks, one shared scene, 50 demos per task).

## Layout

```
diagnostics/
├── README.md               this document
├── phase0/                 Phase 0: shared pipeline + go/no-go pilot
│   ├── env.sh              environment for every shell / job (sourced by all three parts)
│   ├── requirements.txt    Python dependencies of phase0 / EXP1 / EXP2
│   ├── src/  scripts/  configs/
│   └── README.md           design, verification, decisions and commands
├── exp1/                   EXP1
│   ├── env.sh  src/  scripts/  tools/
│   ├── reports/fig/        figures (png)
│   └── README.md           design, results, decisions and commands
└── exp2/                   EXP2
    ├── src/  scripts/  configs/
    ├── reports/            figures (png)
    └── README.md           design, results, decisions and commands
```

| Folder | What it is |
|---|---|
| [`phase0/`](phase0/) | Phase 0: a self-contained pipeline (data inspection, ground-truth extraction, encoder wrappers and feature cache, policy training, probes, projection, oracle, rollout evaluation) and a go/no-go pilot with DINOv2 and R3M |
| [`exp2/`](exp2/) | **EXP2**: which inputs make a policy follow a moved object (state-based policies, arms A0 to A3 and variants), plus the B1/B2 decoder precheck |
| [`exp1/`](exp1/) | **EXP1**: what makes counterfactual augmentation work (frozen DINOv2 features + MLP policy) |

Each part is documented in a single README (design, results with all tables, decisions and deviations,
code map and commands): [`exp1/README.md`](exp1/README.md) and [`exp2/README.md`](exp2/README.md);
their figures are in `exp1/reports/fig/` and `exp2/reports/`. Phase 0 is documented in
[`phase0/README.md`](phase0/README.md) in the same way. Result json files and per-episode logs stay in `$SCRATCH` and are not tracked.

## Main findings

All success rates are in %, with 95% confidence intervals. Differences are paired over the same task, start state
and object displacement, with a cluster bootstrap over (task, start). Conditions: `std` = standard start;
`un6` = one unneeded movable object moved 6 cm; `nd6` = the needed object moved 6 cm (`nd3`, `nd10`, `un10`,
`un15` likewise).

**1. Standard success says little about whether a policy looks at objects (EXP2).** A policy that sees only the
robot's own state, with no object information, succeeds on 78.4% [74.4, 82.3] of standard LIBERO-Goal episodes
(full-state policy: 97.0%). When the needed object moves 6 cm it falls to 8.4%, versus 49.0% for the full-state
policy.

**2. Failures are mostly "goes to where the object used to be" (EXP2, EXP1).** Gripper closing points follow
only about 40% of the displacement for the full-state policy (median f = 0.38), and about 5 to 8% for the
vision policies in EXP1 (4 to 8% of episodes close nearer the new position; f is 0 for a policy with no object
information, 1 for full tracking).

**3. Removing absolute robot position is not enough (EXP2).** Never-moving objects (furniture, untouched
objects) have a relative position equal to a constant minus the absolute end-effector position, so the "clock"
stays in the input. Removing joints and absolute position gives +2.7 [−0.6, +6.0] at `nd6`. Giving only the
relative positions of the objects the task needs (arm A2, post hoc, not pre-registered) gives +30.5 [+24.6, +36.4]
at `nd6`, confirmed on unused start states: +27.9 [+20.7, +35.2].

**4. Required precision is about 1 to 1.5 cm (EXP2).** With per-episode constant noise on the object positions,
A2 keeps +21.0 pp at 1 cm and no advantage at 2 cm. The best DINOv2 decoder has an error of 1.67 cm per axis on
the picked object (1.9 to 2.8 cm for the wine bottle), so a decoder plus A2 policy was not pursued.

**5. For unneeded objects, label-consistent perturbation is what helps (EXP1).** Counterfactual augmentation
(move unneeded objects, re-render, keep actions) beats re-rendering alone by +7.3 [+3, +11] at `un6` and +18.7 at
`un15`. Adding feature noise without moving anything gives about 70% of the `un6` gain and equals augmentation at
10 cm; augmentation is better at 15 cm (−7.0 [−12, −2] for noise). Moving the *needed* object with unchanged
actions removes the gain.

**6. For needed objects, new image variation is not enough (EXP1).** Only retargeted demonstrations (arm
trajectories regenerated to follow the moved object) improve `nd6`: +28.6 [+21, +36] over re-rendering alone, of
which about +10 comes from the controller's trajectories alone. They move the grasp point toward the new
position in 44% [36, 53] of episodes; the other policies do so in 4 to 8%.

**7. Measurement caveats.** "Used" (erasure hurts) does not mean "tracks the object": erasing the needed object
costs 22 to 28 pp, yet `nd6` stays at 15 to 19% and the gripper still closes at the old position. Part of the
gap between original and re-rendered training data is a rendering mismatch with the online evaluation renderer
(re-rendered-only training recovers about two thirds of the gap).

## Naming notes

- `A0`, `A1`, `A2`, `A3` in **EXP2** are input sets of a state-based policy (A0 all objects, A1 without joints and
  absolute end-effector position, A2 relative positions of needed objects only, A3 robot state only; also A1b, and
  the A2 splits A2p / A2g).
- `A2`, `A6`, `A10` in **EXP1** are augmentation arms whose unneeded-object displacement is at most 2, 6 and
  10 cm. They are unrelated to the EXP2 arms of the same name.
- EXP1 policy arms: `B0` original demos ×3, `R` original + re-rendered, `B0rr` re-rendered only, `E1noise`,
  `E2wrong`, `E3app`, `E3holdout`, `E5rt`, `E5ctrl` (see [`exp1/README.md`](exp1/README.md)).
- Task numbers: EXP2 numbers tasks from 1 (#1 open the middle drawer ... #10 put the wine bottle on the rack); EXP1 uses
  0-based task indices (task 0 = open the middle drawer).

## Setup

These parts use their own environment (`phase0/requirements.txt`, run from the repository root), separate from the
team's root `requirements.txt`.

```bash
export SCRATCH=/path/to/large/storage        # data, caches, features, checkpoints and outputs go to $SCRATCH/phase0
source phase0/env.sh                         # sets REPO, P0, caches, LIBERO paths, PYTHONPATH; needed in every shell / job
conda create -y -p $P0/envs/p0 python=3.10 pip cmake -c conda-forge      # or point P0_ENV to an existing environment
pip install -r phase0/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $LIBERO_DIR
(cd $LIBERO_DIR && git checkout 8f1084e && pip install -e . --no-deps)
python phase0/scripts/download_data.py      # LIBERO-Goal demonstrations (50 per task)
```

- LIBERO is used unmodified, at commit `8f1084e`. The demonstrations and the pretrained encoder weights (DINOv2 from
  Hugging Face; R3M / VC-1 checkpoints, URLs in `phase0/src/encoders.py`) are downloaded separately.
- Scripts find the code through `$REPO` (set by `phase0/env.sh`) and the data through `$SCRATCH`, so keep the folder
  layout: EXP2 loads `phase0/src/common.py` by path, and EXP1 imports from `phase0/src`.
- SLURM files (`*.sbatch`) contain `YOUR_ACCOUNT` / `YOUR_PARTITION` placeholders; set them for your cluster. Submit
  them after sourcing `phase0/env.sh` (the environment is passed to the job).
- Compute: encoder feature extraction and EXP1 rollouts ran on one GPU (exclusive-process mode, so one CUDA
  process at a time). EXP2 rollouts use CPUs only (OSMesa rendering).

## Reproducing

1. Phase 0: [`phase0/README.md`](phase0/README.md) (data inspection, ground-truth extraction, feature cache, pilot).
2. EXP2: [`exp2/README.md`](exp2/README.md) lists every command, including the confirmation run, noise runs and B1/B2.
3. EXP1: [`exp1/README.md`](exp1/README.md) (rendering, retargeting, training of each arm, evaluation stages, report).

Large artifacts (datasets, feature caches, checkpoints, the 4.2 GB of EXP2 randomized frames and features,
per-episode logs) are not in the repository.

## Limitations

- EXP1 uses 10 demos per task, 128 px, one encoder (frozen DINOv2) and a small MLP; its standard success is 63 to
  79%, against 93% to 97% in the 50-demo experiments. Findings may not transfer to the 50-demo setting.
- EXP2 uses state-based policies, not images; its stage B (decoder plus policy) was not run beyond the B1/B2 precheck.
- Arm A2 in EXP2 was added after seeing that A1 failed; it is confirmed on unused start states but was not
  pre-registered.
- Retargeted demonstrations in EXP1 were filtered for success (83% passed), which may overstate their benefit.
- In EXP1 the baseline policy shows no "wrongly used" cells, which differs from the team's other experiments. We
  did not find out why.
- The probe threshold for "in z" (R² ≥ 0.5) is lenient relative to the 1 to 1.5 cm precision EXP2 found necessary.
- Object edits are kinematic placements, not physical interaction.

## Credits and references

LIBERO, robosuite, DINOv2, R3M and LEACE are used as released by their authors; see their licenses. Related work:
Dong et al. (ICLR 2026), Fei et al. (LIBERO-Plus, 2025), de Haan et al. (causal confusion, NeurIPS 2019),
Belrose et al. (LEACE, NeurIPS 2023).
