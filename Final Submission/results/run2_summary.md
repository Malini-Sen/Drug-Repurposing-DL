# Run 2 results

Drug–disease prediction (R-GCN + Set Transformer). Test results, mean ± standard deviation over
5 seeds, 100 epochs each. `run1` and `run2` use the same knowledge graph and the same held-out
pairs in every seed.

## Main result

Run 2 is much better at **ranking drugs for a disease**. It is **not** better at telling pairs
apart for drugs that have connections in the graph: that got slightly worse.

## What changed

1. **Wrong answers from all drugs.** Half of the random "wrong" drugs in training now come from all
   drugs. Before, they all came from drugs with a drug–disease record.
2. **Unknown nodes in training.** A drug, disease or gene with no visible edge in a training step is
   treated as "unknown", as it already was in testing.
3. **New ranking rule.** The roughly 8,900 of 13,674 drugs with no edges are now ranked last.
   Before, they shared one untrained score that sat above most correct answers.

## Ranking: which drug treats this disease?

"Run 1 re-scored" is the old model with only change 3, which separates the effect of the rule from
the effect of training. The popularity list uses no model: it orders drugs by their number of
approvals.

| Metric | Run 1 | Run 1 re-scored | **Run 2** | Popularity list |
|---|---|---|---|---|
| MRR (higher is better) | 0.021 ± 0.003 | 0.021 ± 0.003 | **0.040 ± 0.004** | 0.028 ± 0.004 |
| Correct drug in top 10 | 4.2 ± 0.6% | 4.2 ± 0.6% | **7.3 ± 1.1%** | 3.8 ± 0.6% |
| Correct drug in top 50 | 10.8 ± 1.2% | 11.4 ± 1.0% | **19.4 ± 1.8%** | 8.5 ± 0.4% |
| Correct drug in top 100 | 15.8 ± 2.3% | 17.1 ± 1.7% | **26.8 ± 1.7%** | 12.4 ± 0.9% |
| Median rank (lower is better) | 7,827 ± 931 | 1,278 ± 98 | **663 ± 57** | 1,696 ± 90 |

- The drop in median rank from 7,827 to 1,278 comes from the **ranking rule** alone.
- The gains near the top of the list come mainly from the **training changes**. Run 2 beats the
  re-scored Run 1 on MRR, top 10, top 100 and median rank in all 5 seeds.
- Run 2 beats the popularity list on every ranking metric above.

## Pairs: real approval or not?

The ranking rule does not affect these scores.

| Metric | Run 1 | Run 2 | Run 2 compared with Run 1 |
|---|---|---|---|
| AUPRC, all pairs | 0.519 ± 0.015 | 0.530 ± 0.016 | better in 5 of 5 seeds |
| AUROC, all pairs | 0.822 ± 0.004 | 0.802 ± 0.008 | **worse** in 5 of 5 |
| Precision in top 100 | 0.832 ± 0.054 | 0.890 ± 0.012 | higher on average |
| AUPRC, drugs with edges | 0.580 ± 0.012 | 0.540 ± 0.019 | **worse** in 5 of 5 |
| AUROC, drugs with edges | 0.841 ± 0.006 | 0.806 ± 0.010 | **worse** in 5 of 5 |
| AUROC, drugs with no edges | 0.498 ± 0.010 | 0.688 ± 0.020 | see below |
| AUROC, approved against failed | 0.585 ± 0.054 | 0.671 ± 0.043 | better in 5 of 5 (only about 47 failed pairs) |

- **The gain on drugs with no edges is not knowledge about drugs.** All of them receive the same
  score for a given disease, so the 0.688 comes entirely from which disease is asked about.
- The small rise in overall AUPRC should therefore not be presented as better drug prediction.

## Caveats

- The share of wrong answers drawn from all drugs (50%) was chosen on validation data from **one
  seed**, comparing 0%, 50% and 100%.
- The ranking rule was first spotted by checking Run 1 on its **test** pairs, so it was not chosen
  purely on validation.
- About 20% of held-out approvals are on drugs with no edges. The model cannot place any of them in
  the top 100.
- It is not yet confirmed that the disease–gene scores exclude drug or clinical evidence. If they
  include it, all scores above may be too high.
- Every example is a single drug, so drug combinations are not tested.

## Suggested next steps

1. Confirm which evidence sources went into the disease–gene scores.
2. Give drugs structural features (molecular fingerprints), so that drugs with no edges can be told
   apart.
3. Try values between 0% and 50% on validation, to recover some of the lost pair performance.
4. Try more epochs: the best model came at epochs 75 to 100 of 100.

## Files

Results are in `runs/run2/`: `summary.csv`, and for each seed `test_metrics.json`,
`test_predictions.csv` and `top_drugs.csv`.
