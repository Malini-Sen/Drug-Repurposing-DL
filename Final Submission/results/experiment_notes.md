# Experiment notes (29 November 2026)

## Seed 0 comparison

Before the 5-seed run, three new versions were each trained for 100 epochs on seed 0. They differ
in how many of the training "wrong answer" drugs were drawn from all drugs. The rest came from
drugs that already have a drug–disease record.

These are **validation** scores, not test results. All rows use the new ranking rule, which places
drugs with no edges last.

| Version | AUPRC (higher is better) | MRR (higher is better) | True drug in top 100 | Median rank (lower is better) |
|---|---|---|---|---|
| Old model (`run1`, seed 0) | 0.507 | 0.026 | 15.9% | 1197 |
| New, 0% from all drugs | **0.558** | 0.014 | 15.3% | 1222 |
| New, 50% from all drugs | 0.533 | **0.041** | **26.6%** | **733** |
| New, 100% from all drugs | 0.481 | 0.026 | 20.2% | 895 |
| Popularity list (no model) | n/a | 0.033 | 11.7% | 1590 |

**Chosen: 50%.** It ranks best, while 0% scores higher on AUPRC.

## Caveats

- This is only one seed.
- The benefit of ranking edge-less drugs last was first spotted by checking the `run1` models on
  their **test** pairs. That rule therefore wasn't chosen purely on validation.

## Status of the 5-seed experiment

Finished. Test results are in [run2_summary.md](run2_summary.md).
