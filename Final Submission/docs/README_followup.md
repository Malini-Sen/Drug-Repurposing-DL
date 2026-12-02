# Follow-up experiments and explanations

One change at a time from the chosen model, compared on **validation** data over 5 seeds, plus two
analysis tools that read a finished model (`analysis/explain.py`, `analysis/sampled_eval.py`).
Run every command from the repository root. Nothing here changes the published result; the
shipped model is `checkpoints/final_auto/seed_9`.

## The arms

All start from the chosen settings (phenotype graph, no trial pairs, drug structure on, dropout 0.1,
a quarter of random negatives drawn from all drugs). Defined in `experiments/followup.py` (`ARMS`);
job numbers follow the order of `ARMS`, so only add arms at the end.

| Arm | Change | Question |
|---|---|---|
| `control` | none | Reference, rerun on the same hardware |
| `no_features` | drug structure features off | Do they matter without trial pairs? |
| `tissue` | adds gene–tissue links | needs `data/Dataset_v3_pheno_tissue` (see the main README) |
| `no_ppi` | without gene–gene interactions | |
| `no_phenotype` | without disease–phenotype links | |
| `failed_x10` | failed pairs weigh 10 times more in the loss | Better approved-vs-failed? |
| `mean_pool` | one drug = its graph embedding, no Set Transformer | Does the Set Transformer add anything? |
| `mixed_loss` | half pair loss, half ranking loss | Better ranking? |
| `dim_96`, `dim_128`, `dim_192` | embedding size (default 64) | |
| `layers_1`, `layers_3`, `layers_4` | graph layers (default 2) | |

`dim_192` and `layers_4` need about 10–16 GB of GPU memory; the default size needs about 5.5 GB.
`no_ppi` and `no_phenotype` graphs are derived automatically from `data/Dataset_v3_pheno`.

## Run locally

```bash
python experiments/followup.py list                          # every job and its state
python experiments/followup.py run --arms control mean_pool  # all 5 seeds of each, one after another
python experiments/followup.py run --arms control --seeds 0 1
python experiments/followup.py report                        # writes runs/report.md and report.csv
```
Finished runs are skipped and unfinished ones resume, so run the same command again after an interruption.
Note that `run` goes through arms in the order of `ARMS`, not the order you type them.

## Run on a Slurm cluster

```bash
mkdir -p logs && cp slurm/env.sh.example env.sh        # put your Python environment in env.sh
ACCOUNT=general QOS=general slurm/submit.sh check      # environment check, then one 2-epoch job per arm
slurm/submit.sh trials                                 # memory and seconds per epoch
slurm/submit.sh all                                    # one array job per GPU size
slurm/submit.sh status
slurm/submit.sh report
```
`ACCOUNT` and `QOS` set the Slurm account and queue (course users: `ACCOUNT=courses QOS=course`).
`slurm/job.slurm` holds the partition and GPU request (`gpu:1g.24gb:1`, `gpu:2g.48gb:1` for the large
arms); edit it for your cluster. If your queue limits how many jobs you may submit, submit a few
longer jobs yourself instead, for example:
```bash
sbatch --time=08:00:00 --job-name=fu-small slurm/job.slurm experiments/followup.py run --arms failed_x10 no_ppi
```
A job that hits its time limit saves and resumes when you submit the same command again.
Environment variables for `submit.sh`: `MAXJOBS`, `TIME`, `ACCOUNT`, `QOS`, `SMALL_GPU`, `LARGE_GPU`, `SBATCH`.

## How arms are judged

Validation only, seeds 0–4, each arm minus `control` on the same seed.

| Verdict | Rule |
|---|---|
| accept | Mean gain in `combined` (average of main-group AUPRC and top 100) above 2 standard errors, and better in at least 4 of 5 seeds |
| reject | Failed AUROC or top 100 down by more than 2 standard errors, or `combined` clearly down |
| unclear | Anything else |
| incomplete | Not all 5 seeds finished |

- Only fairly large gains can pass; `unclear` does not mean "no effect".
- With 13 arms, about one will pass or fail by chance. Confirm a winner on new splits before using it:
  `slurm/submit.sh final ARM` trains it on seeds 5–9, then
  `python scripts/test.py --run_dir runs/final_ARM --summary_only`. Report that beside the published result.
- Repeating a run on a GPU does not give identical numbers, which is why `control` is rerun.
- The split hides random drug–disease pairs and blocks related ones; it does **not** hold out whole disease areas.

A partial snapshot of the results is in [../results/followup_partial_report.md](../results/followup_partial_report.md).

## Explanations (`analysis/explain.py`)

```bash
python analysis/explain.py                                          # shipped model, check on 200 validation pairs
python analysis/explain.py --pairs "ivacaftor,cystic fibrosis"      # also explain chosen pairs
python analysis/explain.py --run_dir runs/final_mean_pool --seed 5  # another model
```
Needs a model folder with `best.pt`, `config.json` and `split.parquet` per seed.

1. For a pair, take the edges that feed the drug's and the disease's embeddings.
2. Remove one relation type there, score again, and record the change in the drug's rank.
3. **Faithfulness check** on 200 validation pairs. The "top" relation of a pair is the one whose
   removal moved the rank most. All four must hold, each in 95% of bootstrap resamples: keeping only
   it beats an emptied neighbourhood; removing it lowers AUPRC; and it does better than a random
   relation in both.
4. Paths are written **only if the check passes**.

Output goes to `runs/explain/<model>_seed<k>/`: `report.md`, `check.json`, `relation_effects.csv`
and, if the check passes, `paths.csv`. A pass supports which **relation types** matter to the model;
the model does not compute path by path. A failed check is a real result: say the ablations are not
reliable explanations. A GPU takes about 5 seconds per pair.

## Sampled-negative metrics (`analysis/sampled_eval.py`)

```bash
python analysis/sampled_eval.py
```
Writes `runs/sampled/final_auto.md`: test AUPRC and AUROC with 1 and 10 random negatives per held-out
approval, beside the primary 5-negative numbers. Only the number of negatives matches published
work; the papers' own sampling was not checked, so verify that before comparing in writing.

## Troubleshooting

| Message or problem | What to do |
|---|---|
| `No GPU visible to torch` | Check the `--gres` line in the `.slurm` file and that PyTorch is a CUDA build |
| `out of memory` in `list` | Run the arm on the 48 GB GPU, or report it as not run |
| `was run with other settings` | An arm or a `config.py` value changed after it ran: undo it, or delete that run folder |
| A run failed with `unexpected pos` | A checkpoint file was copied half-way: delete that run folder and run it again |
| `follow-up jobs are still queued or running` | Wait, or `scancel` them first |
| `Bad address` or `Disk quota exceeded` during `pip install` | Install with `--no-cache-dir`, keep `TMPDIR` on a large disk, or build the environment on scratch storage |
