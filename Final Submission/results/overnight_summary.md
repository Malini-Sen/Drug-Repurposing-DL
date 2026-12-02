# Overnight run

Updated 30 November 2026 16:02. Status: **finished**

## Decisions
- base setup: **no_trials** (validation combined 0.532); within 0.01 of tissue, chosen by the preference order
- final settings: **combined_no_trials/combined** (validation combined 0.562, base 0.532)
- final training: `python scripts/train_local.py --kg Dataset_v3_pheno --trial_pairs off --drug_features --dropout 0.1 --negatives_all_drugs 0.25 --seeds 5 6 7 8 9 --run_dir runs/final_auto`

## Problems
- hparams_no_trials/dim_128 seed 0: out of memory
- hparams_no_trials/dim_128 seed 1: out of memory
- hparams_no_trials/layers_3 seed 0: out of memory
- hparams_no_trials/layers_3 seed 1: out of memory

## Validation results

| group | trial | seeds | combined | main AUPRC | top 100 | failed AUROC | top-50 (all) | warnings |
|---|---|---|---|---|---|---|---|---|
| combined_no_trials | combined | 2 | 0.562 | 0.702 | 0.422 | 0.746 | 0.990 |  |
| hparams_no_trials | all_drugs_0.25 | 2 | 0.556 | 0.686 | 0.425 | 0.743 | 0.960 |  |
| hparams_no_trials | dropout_0.1 | 2 | 0.553 | 0.681 | 0.425 | 0.710 | 0.980 |  |
| hparams_no_trials | layers_1 | 2 | 0.534 | 0.655 | 0.412 | 0.765 | 0.980 |  |
| hparams_no_trials | id_dropout_0.4 | 2 | 0.530 | 0.652 | 0.408 | 0.682 | 0.970 |  |
| hparams_no_trials | weight_decay_0.01 | 2 | 0.528 | 0.649 | 0.407 | 0.688 | 0.960 |  |
| hparams_no_trials | negatives_10 | 2 | 0.524 | 0.650 | 0.398 | 0.703 | 0.990 |  |
| hparams_no_trials | weight_decay_0.0001 | 2 | 0.518 | 0.638 | 0.398 | 0.674 | 0.970 |  |
| hparams_no_trials | steps_20 | 2 | 0.514 | 0.640 | 0.388 | 0.680 | 0.990 |  |
| hparams_no_trials | all_drugs_0.75 | 2 | 0.514 | 0.632 | 0.396 | 0.678 | 0.980 |  |
| hparams_no_trials | lr_0.001 | 2 | 0.501 | 0.626 | 0.377 | 0.695 | 0.970 |  |
| hparams_no_trials | id_dropout_0 | 2 | 0.500 | 0.624 | 0.376 | 0.686 | 0.990 |  |
| hparams_no_trials | dropout_0.35 | 2 | 0.499 | 0.615 | 0.382 | 0.693 | 0.980 |  |
| hparams_no_trials | dim_32 | 2 | 0.462 | 0.576 | 0.349 | 0.676 | 0.930 |  |
| hparams_no_trials | lr_0.01 | 2 | 0.371 | 0.488 | 0.254 | 0.691 | 0.840 |  |
| hparams_no_trials | dim_128 | 0 | - | - | - | - | - | out of memory |
| hparams_no_trials | layers_3 | 0 | - | - | - | - | - | out of memory |
| setups | no_trials | 2 | 0.532 | 0.658 | 0.406 | 0.692 | 0.940 |  |
| setups | tissue | 2 | 0.525 | 0.644 | 0.406 | 0.717 | 0.980 |  |
| setups | base | 2 | 0.511 | 0.633 | 0.388 | 0.704 | 0.990 |  |
| setups | no_features | 2 | 0.504 | 0.623 | 0.384 | 0.724 | 0.980 |  |
| setups | trials_positive | 2 | 0.497 | 0.584 | 0.411 | 0.441 | 0.310 | failed-pairs,top-50 |

## Final test: chosen settings on new splits (main disease group)

| metric | model | popularity list |
|---|---|---|
| AUPRC | 0.672 ± 0.019 | 0.314 ± 0.009 |
| AUROC | 0.868 ± 0.011 | 0.558 ± 0.014 |
| top 10 | 0.148 ± 0.015 | 0.057 ± 0.006 |
| top 100 | 0.397 ± 0.034 | 0.143 ± 0.009 |
| median rank | 233 ± 54 | 1541 ± 162 |

From 5 seed(s) in `runs/final_auto/`. Test pairs overlap partly with earlier runs: report this as a second round of testing.

All models: `runs/test_all.csv`. Sweep details: `python experiments/sweep.py --report`.
