Run every command from the repository root.

# Comparing setups, tuning hyperparameters and final testing

How to use `sweep.py`, `slurm/sweep.slurm` and `test_all.py`. General project information is in
[the main README](../README.md).

## The order of work

```
1. sweep.py --stage setups      which data setup?            (validation only)
2. sweep.py --stage hparams     which hyperparameters?       (validation only)
3. sweep.py --stage combined    do the good changes add up?  (validation only)
4. scripts/train_local.py            train the chosen setup on new splits (5 seeds), tests it
5. test_all.py                  final test results of every model in one table
```

**Why validation only:** the test pairs are the final exam. If you choose settings by looking at
test scores, the reported score is higher than the model deserves. Steps 1–3 never score test
pairs.

## Before a new sweep

Results in `runs/sweep/` are tied to the settings they were made with: the script refuses to mix runs
made with different `config.py` defaults. The defaults in `src/regimen/config.py` are the settings of
the final model (`dropout` 0.1, `negatives_all_drugs` 0.25, `TRIAL_PAIRS` off). If you change a default,
or sweep a value that now equals a default, start from a fresh folder:

```bash
mkdir -p runs/old && mv runs/sweep runs/test_all.csv runs/test_all_choice.json runs/old/
```
Use `--base no_trials` for the hyperparameter stage.

## Run everything unattended (overnight)

```bash
scripts/overnight.sh                    # does steps 1-5; also resumes
tail -f runs/overnight.log        # watch
scripts/overnight.sh stop               # stop after saving
cat runs/overnight_summary.md     # decisions, problems and results
```

The script keeps the laptop awake while it runs, also with the lid closed, and continues if you
close the terminal or VSCode. Plug in the charger and leave room for cooling. It is for the local
machine; on the HPC use the batch script below.

How it decides, without asking:

| Decision | Rule |
|---|---|
| Base setup | Best validation `combined` among setups with no warning and all seeds done. Setups within 0.01 are a tie, settled in this order: `no_trials`, `base`, `tissue`, `trials_positive`, `no_features` |
| All setups have a warning | Stops before tuning and says why |
| Final settings | The base setup, unless a tuned trial without a warning beats it by more than 0.01 |
| `dim_128`, `layers_3` | Run last, with a longer time limit; whether they fit in 8 GB is not measured. `--skip_large` leaves them out |
| A job crashes or runs over 75 minutes (150 for large and combined) | Noted under "Problems", skipped; the next run retries it if it left no result |

Then it trains the final settings on seeds 5–9 into `runs/final_auto/` and runs `test_all.py` for
every model. Edit `PREFERENCE` and the time limits at the top of `overnight.py`.

**Time (estimate):** about 5–19 hours, so one night may not be enough. Run `scripts/overnight.sh` again
to continue; finished runs and earlier decisions are kept. To start afresh, delete
`runs/overnight_state.json`, `runs/test_all_choice.json`, `runs/final_auto/` and `runs/sweep/`.

## Before you start

| Need | Check |
|---|---|
| Python environment | `pyenv shell DL` (local) |
| Graphs | `Dataset_v3_pheno/` and `Dataset_v3_pheno_tissue/` exist. To rebuild: `python "data_pipeline/build_kg.py" --add phenotypes` (and `--add phenotypes tissues`) |
| Disk | About 70 MB per run, 3–4 GB for all stages |
| GPU | Close other programs that use it. One run needs about 5.5 GB |

**Time (estimates).** About 4–5 s per epoch on the RX 7700S. With early stopping a run takes
50–300 epochs, so roughly 5–25 minutes.

| Stage | Runs (2 seeds) | Rough time |
|---|---|---|
| setups | 10 | 1–4 hours |
| hparams | 32 new (plus the base runs from setups) | 3–13 hours |
| combined | 2 | under 1 hour |

## Step 1: compare setups

```bash
python experiments/sweep.py --stage setups --list      # shows the jobs; runs nothing
python experiments/sweep.py --stage setups             # runs them, then prints the report
```

| Trial | What differs from `base` | Question it answers |
|---|---|---|
| `base` | phenotype graph, trial pairs as graph links, drug features | |
| `no_trials` | trial pairs not used at all | Do trial links help? |
| `trials_positive` | trial pairs also as weak positives (as in run 3) | Is the failed-pair fault gone in the others? |
| `tissue` | adds tissue links | Do tissues help together with phenotypes? |
| `no_features` | no drug structure features | Do structures help without trial positives? |

**Stop and resume:** press Ctrl+C once (it saves after the current epoch). Run the same command
again to continue. Finished runs are skipped.

**Part of a stage:** `--only base no_trials`, or `--seeds 0`.

## Step 2: tune hyperparameters

Pick the best setup from step 1 and pass it as `--base`:

```bash
python experiments/sweep.py --stage hparams --base base --list
python experiments/sweep.py --stage hparams --base base
```

Each trial changes **one** setting. The base runs from step 1 are reused as the reference.

## Step 3: combine what helped

```bash
python experiments/sweep.py --stage combined --base base
```

This builds one trial from every change that beat the base by more than 0.01 without a warning,
taking at most one value per setting, and runs it. Changes don't always add up, so compare its
score with the single changes. If fewer than two changes helped, it says so and does nothing.

## Reading the report

```bash
python experiments/sweep.py --report                   # any time; also saved to runs/sweep/report.csv
```

All numbers are validation scores, averaged over seeds.

| Column | Meaning | Better |
|---|---|---|
| `combined` | Average of main-group AUPRC and top-100. **Used to rank trials** | higher |
| `auprc` | Held-out approvals ranked above other pairs (main group) | higher |
| `hits@100` | Share of held-out approvals in the top 100 drugs for the disease | higher |
| `mrr` | Rewards placing the right drug near the very top | higher |
| `median_rank` | Typical position of the right drug | lower |
| `all_auprc`, `all_p@50` | Same views over **all** diseases; `all_p@50` = how many of the 50 most confident pairs are real | higher |
| `failed_auroc` | Can it tell approved from failed drugs? 0.5 is a coin toss | higher |
| `best_epoch`, `stop_epoch` | Where the best model was, and where training ended | |
| `vs base` | Change in `combined` against the base setup; `noise` if within 0.01 | |

**Warnings** (a flagged trial is never suggested):

| Warning | Meaning |
|---|---|
| `failed-pairs` | `failed_auroc` below 0.55 |
| `top-50` | `all_p@50` below 0.50 |

**How to decide**

1. Ignore flagged trials.
2. Prefer clear gains. Gaps under 0.01, or smaller than the `±` shown, are probably chance.
3. Between two close trials, choose the simpler or cheaper one.
4. To confirm finalists, give them (and the base) more seeds:
   ```bash
   python experiments/sweep.py --stage hparams --base base --only base lr_0.001 dim_32 --seeds 0 1 2 3 4
   ```
   The suggestion then comes from the trials with the most seeds.
5. Check `stop_epoch`: if many runs end at the 300-epoch limit, raise `EPOCHS` in `config.py`.

## Tuning each hyperparameter

| Setting | Default | Tried | What it does | Cost |
|---|---|---|---|---|
| `lr` | 0.003 | 0.001, 0.01 | Step size. Too high: unstable or early peak. Too low: slow, may hit the epoch limit | |
| `weight_decay` | 0.001 | 0.0001, 0.01 | Shrinks weights; raise if validation falls while training loss keeps dropping | |
| `dropout` | 0.1 | 0.1, 0.35 | Randomly ignores parts of the network; higher fights over-fitting | |
| `dim` | 64 | 32, 128 | Size of every embedding (divisible by `heads`). Larger can learn more and over-fit more | 128: expected to need more than 8 GB (not measured) |
| `gnn_layers` | 2 | 1, 3 | How many steps away a node can see | 3: more memory and time (not measured) |
| `negatives_per_positive` | 5 | 10 | Random "wrong" pairs per approval in training | Slightly slower |
| `negatives_all_drugs` | 0.25 | 0.25, 0.75 | Share of wrong drugs drawn from all drugs. Higher helps ranking, lower helps pair accuracy | |
| `steps_per_epoch` | 10 | 20 | Model updates per epoch | About double the epoch time |
| `drug_id_dropout` | 0.2 | 0, 0.4 | How often a drug's own embedding is hidden so structure features are used | Only with drug features |

Also available, not in the default list: `heads`, `num_sab`, `ff_mult`, `grad_clip`.

**Early stopping** is set in `config.py`. Keep it the same across trials you compare.

| Setting | Default | Meaning |
|---|---|---|
| `SELECT_METRIC` | `combined` | What picks the best model and drives stopping |
| `EPOCHS` | 300 | Upper limit |
| `MIN_EPOCHS` | 50 | Never stop before this |
| `VAL_EVERY` | 5 | Validate every n epochs |
| `PATIENCE` | 10 | Stop after this many validations without a real gain (10 × 5 = 50 epochs) |
| `MIN_DELTA` | 0.002 | Smallest gain that counts; the best model is saved on any gain |

### Adding your own trials

Edit the top of `sweep.py`:

```python
HPARAMS = {
    ...
    "lr_0.005": {"lr": 0.005},
    "wide_and_shallow": {"dim": 96, "gnn_layers": 1},
}
```

- Keys are `config.py` names in lower case. A setup may also change `kg` and `trial_pairs`.
- **Don't change the values of a trial that already ran.** The script refuses. Give it a new name.
- Changing a default in `config.py` also changes every trial. The script then refuses to run
  trials saved with the old value (except `EPOCHS`, `PATIENCE` and `MIN_EPOCHS`); move or delete
  `runs/sweep/` first.

## Step 4: final training

The report prints the command for the best trial, for example:

```bash
python scripts/train_local.py --kg Dataset_v3_pheno --trial_pairs graph --drug_features \
    --seeds 5 6 7 8 9 --run_dir runs/run4
```

Seeds 5–9 hold out new pairs. Some of them were test pairs in earlier runs, so describe these
results as a second round of testing.

## Step 5: test every model

```bash
python experiments/test_all.py                                  # all sweep models
python experiments/test_all.py --runs runs/run4 runs/run3       # plus these run folders
python experiments/test_all.py --summary_only                   # rebuild the table without testing
```

| Output | Content |
|---|---|
| Printed table, `runs/test_all.csv` | One row per model: main-group AUPRC, AUROC, top 10, top 100, MRR, median rank; all-disease AUPRC and top-50 precision; approved-against-failed AUROC; popularity list |
| Each seed folder | `test_metrics.json`, `test_predictions.csv`, `top_drugs.csv` |
| `runs/test_all_choice.json` | The headline model, recorded from validation before testing |

- The row marked `*` is the headline: the best **validation** trial. Report that one. If a
  different row has a higher test score, **do not** switch to it.
- The record is kept on later runs. Delete it only if no test result has influenced your trials.
- If every trial has a warning, the best one is still recorded and its warnings are printed.
- Models are grouped in blocks that share the same test pairs. Compare only within a block.
  Run 4 (seeds 5–9) appears in its own block.
- Unfinished or failed runs are skipped and listed.
- About a minute per seed and model, so allow about an hour for a full sweep (estimate).

## Running on the HPC with the batch script

`slurm/sweep.slurm` runs any of these scripts: everything after the script name is the Python command.
These steps have not been tried on the cluster.

### 1. Copy the project and set up Python

Follow [Run on the HPC](README.md#run-on-the-hpc) in the README, then add your activation line
to `slurm/sweep.slurm`:

```bash
source ~/envs/regimen/bin/activate
```

### 2. Trial job

```bash
python experiments/sweep.py --stage setups --list                       # job numbers
sbatch --time=00:30:00 slurm/sweep.slurm sweep.py --stage setups --index 0 --max_minutes 20
tail -f slurm-<jobid>.out
```

### 3. Submit a stage

One job per trial and seed (recommended):

```bash
sbatch --array=0-9 slurm/sweep.slurm sweep.py --stage setups
sbatch --array=0-33 slurm/sweep.slurm sweep.py --stage hparams --base base
```

`--list` prints the right array range. Limit jobs running at once with `--array=0-33%4`.
Or run a whole stage in one job: `sbatch slurm/sweep.slurm sweep.py --stage setups`.

**Wait for one stage to finish before submitting the next.** The hyperparameter stage reuses the
base runs, and the combined stage needs the hyperparameter results.

### 4. Monitor, resume, report

```bash
squeue -u $USER
python experiments/sweep.py --report                                    # no GPU needed
```

- Jobs save and stop 10 minutes before the time limit. **Submit the same command again** to
  resume; finished runs are skipped.
- A job that stopped at the limit may show as COMPLETED. Look for `stopped:` in its log, or check
  `--list` for runs still marked `started`.
- After an out-of-memory or failed run, fix the cause and add `--retry_failed`. For more memory:
  `sbatch --gres=gpu:2g.48gb:1 --array=... slurm/sweep.slurm sweep.py ... --retry_failed`.
- Time limit of 2 hours: add `--time=02:00:00` before `slurm/sweep.slurm`.

### 5. Final training and testing

```bash
sbatch --array=5-9 slurm/train.slurm --kg Dataset_v3_pheno --trial_pairs graph --drug_features --run_dir runs/run4
sbatch slurm/sweep.slurm test_all.py --runs runs/run4
```

Use the settings the report suggested. In an array, `slurm/train.slurm` takes the seed from the
array number, so leave out `--seeds`.

### 6. Copy results back

```bash
rsync -av <user>@<cluster-address>:~/regimen/runs/ ./runs/
python experiments/test_all.py --summary_only
```

Runs made on the cluster can be tested locally: the graph is found by its folder name.

## Troubleshooting

| Message | What to do |
|---|---|
| `... was run with other settings` | You edited a trial that already ran: rename it, or delete its folder |
| `belongs to a different run` | Settings changed since the run started: use a new folder or undo the change |
| `made with other split settings or another graph` | The graph was rebuilt: use a fresh `runs/sweep/` |
| `out of memory` in the report | Run it on the HPC with `--retry_failed`, or lower `EDGE_CHUNK` and `EVAL_CHUNK` |
| The whole script crashes on a large trial (local) | Skip `dim_128` / `layers_3` there: list the others with `--only`, and run those two on the HPC |
| `nothing to combine` | Fewer than two changes helped; use the best single change |
| `does not exist: build it` | Build that graph with `build_kg.py` |
| `HIP error` or memory access fault (local) | Run `sweep.py` itself, which sets the GPU variables; don't import its parts in your own script |
