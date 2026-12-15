# What Should a Visual Representation Encode for Robot Learning?

Code for the EECS 442 (Fall 2026) project by Yunzhu Deng, Qixin Xiao and Yiduo Liu.

Robot policies built on frozen pretrained encoders are usually ranked by in-distribution success. We ask, for each
task-relevant scene attribute, three questions:

| Question | Test |
|---|---|
| **Needed?** Does the task require it? | Task goal + a state-oracle policy with the attribute removed |
| **Decodable?** Is it in the features `z`? | Linear probe from `z` to the attribute |
| **Used?** Does the policy rely on it? | Erase it from `z` (INLP / LEACE) and compare with a rank-matched random eraser |

and then use the answers to choose a fix (counterfactual augmentation with fixed actions; a target buffer for
navigation).

## Repository layout

```
.
├── encoder_study/   six-encoder pilot and single-task experiments: features, BC policies, probes,
│                    INLP erasure vs. random control, counterfactual augmentation, LIBERO-Plus
└── diagnostics/     ground-truth pipeline (phase0/), augmentation decomposition (exp1/),
                     state-based input study (exp2/)
```

## Diagnostic extensions
| Folder | Report | Author | Docs |
|---|---|---|---|
| [`encoder_study/`](encoder_study/) | pilot (Table 2), single-task erasure tests, LIBERO-Plus | Yiduo Liu | [`encoder_study/README.md`](encoder_study/README.md) |
| [`diagnostics/`](diagnostics/) | state-based study and decomposition of the augmentation gain (Table 3) | Yunzhu Deng | [`diagnostics/README.md`](diagnostics/README.md) |

The two folders are independent: each has its own `requirements.txt` (versions differ, e.g. `transformers`), its own
environment scripts and its own README with commands. Run commands from inside the folder.

## Data

LIBERO-Goal demonstrations come from the Hugging Face mirror `yifengzhu-hf/LIBERO-datasets`; LIBERO-Plus and the
encoder checkpoints are downloaded separately (see each folder's setup notes). Datasets, feature caches, checkpoints
and logs are not tracked.

## References

LIBERO (Liu et al., 2023), LIBERO-Plus (Fei et al., 2025), INLP (Ravfogel et al., 2020), LEACE (Belrose et al., 2023),
amnesic probing (Elazar et al., 2021).
