# Run 3 results

Drug–disease prediction (R-GCN + Set Transformer) on the rebuilt Open Targets 26.09 graph
(`Dataset_v2/`), with trial pairs as weak positives and drug structure features. 5 seeds,
100 epochs, test pairs scored once. Mean ± standard deviation.

**These numbers are not comparable with Run 1 or Run 2:** the graph, held-out pairs and disease
groups all differ.

## Bottom line

- **Ranking drugs for a disease works well** compared with a popularity list.
- **Two serious faults:** the model scores failed drugs as highly as approved ones, and its most
  confident pairs across all diseases are mostly wrong. Both appear when trial pairs are added.
- **Recommendation:** do not present this as the final model. Remove trial pairs from training and
  check again.

## Main result: diseases with 3 or more approved drugs, excluding vague terms

| Metric | Model | Popularity list | Seeds where model is better |
|---|---|---|---|
| Correct drug in top 10 | **10.5 ± 1.8%** | 5.4 ± 0.7% | 5 of 5 |
| Correct drug in top 100 | **34.5 ± 5.1%** | 13.7 ± 0.8% | 5 of 5 |
| MRR (higher is better) | 0.059 ± 0.010 | 0.047 ± 0.009 | 3 of 5 |
| Median rank of 10,734 drugs (lower is better) | **280 ± 75** | 1,443 ± 122 | 5 of 5 |
| AUPRC, pairs | **0.597 ± 0.024** | 0.313 ± 0.010 | 5 of 5 |
| AUROC, pairs | 0.854 ± 0.009 | 0.563 ± 0.015 | |

## Other groups

| Group | Top 100: model / popularity | Median rank: model / popularity |
|---|---|---|
| All diseases | 30.3% / 11.6% | 394 / 1,668 |
| 5 or more approved drugs | 34.1% / 13.2% | 278 / 1,466 |
| 1–2 approved drugs | 19.3% / 11.8% | 758 / 1,115 |
| Vague terms | 23.8% / 6.9% | 781 / 2,494 |

## Faults

| Test result | Model | Meaning |
|---|---|---|
| AUROC, approved against failed | 0.436 ± 0.039 | Worse than a coin toss (0.5) |
| Precision of the 50 highest-scored pairs, all diseases | 30% (popularity: 74%) | Most confident predictions are mostly wrong |
| Same, main group | 73% (popularity: 78%) | Slightly behind popularity |
| Top-20 drug scores of 0.97 or higher | 59% | Scores are not usable as probabilities |

### Where the faults come from

Validation data, same graph, 2 seeds:

| Setup | AUPRC, all diseases | Top-50 precision, all | Approved against failed (AUROC) | Main-group AUPRC | Main-group top 100 |
|---|---|---|---|---|---|
| No trial pairs | 0.554 | 89% | 0.68 | 0.588 | 33.0% |
| + trial pairs | 0.434 | 26% | 0.45 | 0.595 | 33.9% |
| + trial pairs + drug features | 0.424 | 29% | 0.44 | 0.586 | 37.4% |

- Without trial pairs, a typical failed pair scores near 0. With them it scores 0.81–0.87, above
  a typical approved pair.
- A likely reason: every failed pair was also trialled, and trial pairs teach the model that
  "looks trialled" means positive.
- Trial pairs were kept because the agreed rule looked only at the two main-group columns, where
  the gain was very small. The rule missed this damage.

## How the setup was chosen (validation only, 2 seeds)

| Change | Decision |
|---|---|
| Trial pairs | Kept by the rule; see the faults above |
| Drug structure features | Kept: top 100 and median rank better in both seeds, but average AUPRC and MRR slightly lower. No keep rule had been set |
| Phenotype links | Rejected: no real change (top 100 37.1% against 37.4%) |
| Tissue links | Rejected: slightly worse (top 100 35.1%) |

## Caveats

- Two seeds are few for choosing between setups; differences of a few points are within noise.
- Model choice within a seed uses main-group AUPRC. In seeds 1 and 4 it peaked early (epochs 40
  and 15), and seed 4 then ranked noticeably worse.
- Disease–gene links exclude drug and clinical evidence but keep literature evidence, which may
  mention drug studies.
- Every example is a single drug, so drug combinations are not tested.
- A high-ranked pair with no record is a suggestion to check, not evidence that it works.

## Suggested next steps

1. On validation, compare drug features **without** trial pairs, and trial pairs as graph links
   only (not as positives). Judge all columns of the fault table.
2. Test the chosen setup on new splits (seeds 5–9), and say that this is a second round of
   testing.
3. Select the best epoch on a ranking score as well as AUPRC.

## Files

`runs/run3/` (results per seed), `runs/compare_v2/` and `runs/compare_v3/` (comparisons).
