# Follow-up experiments: partial validation results

**Snapshot, 2 December 2026: 29 of 70 runs finished.** Run `python experiments/followup.py report`
for the current table. Validation data only, paired with `control` on the same seeds. An arm is
accepted only if its mean gain in `combined` exceeds 2 standard errors and is positive in at least
4 of 5 seeds. No arm was accepted at the time of this snapshot, so the published result is unchanged.

| arm | seeds done | change in combined vs control (mean ± SE) | verdict |
|---|---|---|---|
| control | 5 | reference (combined 0.546) | reference |
| no_features | 5 | −0.039 ± 0.009 (failed-drug AUROC −0.025) | reject: the structure features help |
| dim_192 | 5 | −0.071 ± 0.014 (top 100 −0.063) | reject: larger is worse |
| layers_4 | 5 | −0.015 ± 0.014 | unclear: deeper did not help |
| mean_pool | 5 | +0.015 ± 0.010 (better in 4 of 5 seeds) | unclear: averaging is at least as good as the Set Transformer |
| tissue | 4 | +0.003 ± 0.019 | incomplete |
| other arms | 0 | not run yet | incomplete |
