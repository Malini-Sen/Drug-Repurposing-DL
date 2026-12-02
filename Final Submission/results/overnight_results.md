# Overnight run results (30 November 2026)

Drug–disease prediction (R-GCN + Set Transformer). Setups and hyperparameters compared on
validation data, then the chosen settings trained on 5 new splits and tested. The run took 11.4
hours and finished.

## Bottom line

- **The model clearly beats the popularity list** on new splits: the correct drug is in the top 100
  for 39.7% of held-out approvals, against 14.3%.
- **The two faults seen in run 3 are gone.** They were caused by using trial pairs as positives.
- **Chosen settings:** phenotype graph, no trial pairs, drug structure features, dropout 0.1, 25%
  of random negatives drawn from all drugs.
- Telling approved from failed drugs is better, but still only moderate (AUROC 0.74).

## Final test result

Seeds 5–9, mean ± standard deviation. **Main group:** diseases with 3 or more approved drugs,
excluding vague terms.

| Metric | Model | Popularity list |
|---|---|---|
| AUPRC (higher is better) | **0.672 ± 0.019** | 0.314 ± 0.009 |
| AUROC | **0.868 ± 0.011** | 0.558 ± 0.014 |
| Correct drug in top 10 | **14.8 ± 1.5%** | 5.7 ± 0.6% |
| Correct drug in top 100 | **39.7 ± 3.4%** | 14.3 ± 0.9% |
| MRR (higher is better) | **0.080 ± 0.010** | 0.048 ± 0.009 |
| Median rank of 10,734 drugs (lower is better) | **233 ± 54** | 1,541 ± 162 |

The model is better than the popularity list on AUPRC, top 10, top 100, MRR and median rank in
all 5 seeds.

### By seed

| Seed | AUPRC | Top 100 | Median rank | Approved against failed (AUROC) | Best / last epoch |
|---|---|---|---|---|---|
| 5 | 0.675 | 39.1% | 242 | 0.712 | 105 / 155 |
| 6 | 0.681 | 40.9% | 188 | 0.728 | 105 / 155 |
| 7 | 0.663 | 39.8% | 286 | 0.775 | 190 / 200 |
| 8 | 0.647 | 34.7% | 281 | 0.691 | 100 / 150 |
| 9 | 0.696 | 44.2% | 168 | 0.786 | 190 / 240 |

### Other groups

| Group | AUPRC | Top 100: model / popularity | Median rank: model / popularity |
|---|---|---|---|
| All diseases | 0.650 | 36.0% / 12.3% | 322 / 1,803 |
| 5 or more approved drugs | 0.673 | 39.7% / 13.8% | 234 / 1,609 |
| 1–2 approved drugs | 0.507 | 22.3% / 10.6% | 788 / 1,134 |
| Vague terms | 0.636 | 31.2% / 8.1% | 535 / 2,612 |
| Drugs with no connections in the graph | 0.563 | 15.4% / – | 1,620 / – |

### The earlier faults

| Test result | Run 3 | Now | Popularity now |
|---|---|---|---|
| Approved against failed, AUROC | 0.44 | **0.74 ± 0.04** | |
| Precision of the 50 highest-scored pairs, all diseases | 30% | **96%** | 81% |

Run 3 used a different graph and different test pairs, so treat this comparison as indicative. The
controlled comparison is `trials_positive` in the setups table below.

## How the settings were chosen (validation, seeds 0 and 1)

`combined` is the average of main-group AUPRC and top 100. Differences under 0.01 count as noise.

### Setups

| Setup | combined | AUPRC | Top 100 | Failed AUROC | Top-50 precision, all | Note |
|---|---|---|---|---|---|---|
| `no_trials` | **0.532** | 0.658 | 40.6% | 0.69 | 94% | chosen |
| `tissue` | 0.525 | 0.644 | 40.6% | 0.72 | 98% | tie with the chosen one |
| `base` (trial pairs as graph links) | 0.511 | 0.633 | 38.8% | 0.70 | 99% | |
| `no_features` | 0.504 | 0.623 | 38.4% | 0.72 | 98% | noise against `base` |
| `trials_positive` | 0.497 | 0.584 | 41.1% | **0.44** | **31%** | rejected: both faults |

- **Trial pairs as positives cause the faults.** On the same graph, only this setup has them.
- **Trial pairs as graph links cost a little:** `no_trials` beat `base` in both seeds.
- **Tissue links** beat `base` in both seeds. `tissue` still contains trial links, so tissues
  **without** trial pairs have not been tried.
- `no_trials` over `tissue` was a tie, settled by the preference order, not by the scores.

### Hyperparameters (on `no_trials`)

| Change | combined | Against `no_trials` (0.532) |
|---|---|---|
| Negatives from all drugs 0.25 and dropout 0.1 together | **0.562** | +0.030, chosen |
| Negatives from all drugs 0.25 | 0.556 | +0.023, better in both seeds |
| Dropout 0.1 | 0.553 | +0.020, uneven: one seed unchanged |
| 1 graph layer | 0.534 | noise |
| Drug ID dropout 0.4 | 0.530 | noise |
| Weight decay 0.01 | 0.528 | noise |
| 10 negatives per approval | 0.524 | noise |
| Weight decay 0.0001 | 0.518 | −0.014 |
| 20 steps per epoch | 0.514 | −0.018 |
| Negatives from all drugs 0.75 | 0.514 | −0.018 |
| Learning rate 0.001 | 0.501 | −0.031 |
| Drug ID dropout 0 | 0.500 | −0.032 |
| Dropout 0.35 | 0.499 | −0.034 |
| Embedding size 32 | 0.462 | −0.070 |
| Learning rate 0.01 | 0.371 | −0.161 |
| Embedding size 128 | not run | out of memory |
| 3 graph layers | not run | out of memory |

- The combined setting is only 0.006 above "negatives 0.25" alone, so dropout 0.1 adds little
  that can be measured.
- A smaller embedding was clearly worse. A larger one **may** help, but this is untested.
- One graph layer did about as well as two.

## Reliability

- All 40 runs other than the four large ones finished. Peak GPU memory was 5.3 GB.
- Across the 20 tested sweep settings, the order by validation score closely matched the order by
  test score (rank correlation 0.96). Choosing on validation worked.
- `runs/test_all.csv` marks the 2-seed version of the chosen settings (AUPRC 0.704, top 100 43.6%
  on seeds 0 and 1). **Report the 5-seed numbers above instead:** seeds 0 and 1 were used to make
  the choice.

## Caveats

- The test pairs overlap partly with those of earlier runs, so this is a second round of testing.
- Settings were chosen on only 2 seeds.
- 7 sweep runs reached the 300-epoch limit, so some may not have finished improving. The final 5
  seeds did not reach it.
- Phenotype links were kept by choice; this run did not compare against a graph without them.
- Drug features were only tested with trial links present, not in the chosen setup.
- Scores are not probabilities: 89% of top-20 drug scores are 0.97 or higher. Use ranks.
- Disease–gene links keep literature evidence, which may mention drug studies.
- Every example is a single drug, so drug combinations are not tested.
- A high-ranked pair with no record is a suggestion to check, not evidence that it works.

## Suggested next steps

1. Try tissue links without trial pairs, and drug features off, on the chosen settings.
2. Run `dim_128` and `layers_3` on the HPC's larger GPU. A much larger embedding is unlikely to
   fit locally: the default already uses 5.3 of 8 GB.
3. Raise the epoch limit from 300 to about 400 for further tuning.
4. Judge any new change on validation, and keep the test result above as the reported one unless a
   change is clearly better there.

## Files

| File | Content |
|---|---|
| `runs/final_auto/` | The 5 final models, test metrics, predictions and top drugs |
| `runs/sweep/` | Every comparison run; `python experiments/sweep.py --report` shows them |
| `runs/test_all.csv` | Test results of every finished model |
| `runs/overnight_summary.md`, `runs/overnight.log` | The script's own summary and full log |

Final training command:

```bash
python scripts/train_local.py --kg Dataset_v3_pheno --trial_pairs off --drug_features \
    --dropout 0.1 --negatives_all_drugs 0.25 --seeds 5 6 7 8 9 --run_dir runs/final_auto
```

`config.py` now holds these settings as its defaults. They were changed after this run, so see
[README_sweep.md](README_sweep.md) before sweeping again.
