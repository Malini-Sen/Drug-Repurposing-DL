[README.md](https://github.com/user-attachments/files/35795581/README.md)
# Disease-conditioned drug ranking: R-GCN + Set Transformer

Given a disease, rank all 10,734 drugs in a biomedical knowledge graph (built from Open Targets,
release 26.09) so that drugs that really treat it come first. A relational graph network (R-GCN)
reads the graph, a Set Transformer pools the drug(s), and a small network scores the pair.

```
knowledge graph ─▶ R-GCN ─▶ drug embeddings ─▶ Set Transformer (SAB, PMA) ─┐
                      └───▶ disease embedding ─────────────────────────────┴─▶ MLP ─▶ score
```

Pure PyTorch. Runs on a laptop GPU (AMD ROCm or NVIDIA CUDA), on CPU (slowly), and on a Slurm
cluster. **Everything in one place (data, model, training, settings, tests, explanations, how it
supports repurposing): [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).** Architecture only:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

![A real corner of the knowledge graph: cystic fibrosis](docs/images/knowledge_graph_example.png)

## Results

Test results on 5 new random-pair splits (seeds 5–9), mean ± standard deviation. **Main group:**
diseases with 3 or more approved drugs, excluding vague terms. The popularity list ranks drugs by
their number of approvals, with no model.

| Measure | Model | Popularity list |
|---|---|---|
| AUPRC (5 random negatives per approval) | **0.672 ± 0.019** | 0.314 ± 0.009 |
| AUROC | **0.868 ± 0.011** | 0.558 ± 0.014 |
| True drug in top 10 | **14.8 ± 1.5%** | 5.7 ± 0.6% |
| True drug in top 100 (of 10,734) | **39.7 ± 3.4%** | 14.3 ± 0.9% |
| MRR | **0.080 ± 0.010** | 0.048 ± 0.009 |
| Median rank | **233 ± 54** | 1,541 ± 162 |
| Approved vs failed drugs, AUROC | 0.74 ± 0.04 | |

Settings: no trial pairs as positives, drug structure features on, dropout 0.1, 25% of random
negatives drawn from all drugs, early stopping. Chosen on validation data (seeds 0–1).

**Best checkpoint: `checkpoints/final_auto/seed_9`.** Best of the five on validation (combined
0.596) and on 7 of 8 test measures (AUPRC 0.696, top 100 44.2%, median rank 168, approved-vs-failed
AUROC 0.786). Report the 5-seed mean above as the result: seed 9 may have had an easier split.

How the setup was chosen and what else was tried: [results/overnight_results.md](results/overnight_results.md),
[results/test_all.csv](results/test_all.csv), and the follow-up experiments
([partial snapshot](results/followup_partial_report.md)).

**Limits.** Random pair split, not new disease areas. Test pairs partly overlap earlier rounds.
Scores are not probabilities (use ranks). Every example is a single drug, so drug combinations are
not tested. Telling approved from failed drugs is only moderate. About 17% of held-out approvals
are on drugs with no graph links (top-100 rate 15.4%). A top-ranked new pair is a lead to check,
not evidence that it works. The R-GCN of KG-Bench is the closest published model; it was not re-run,
and its numbers are not comparable.

## Folder map

```
src/regimen/            the package
    config.py             every setting and default
    data/                 load_kg.py (graph loader), split.py (pair split), derive.py (graph without a relation)
    models/model.py       R-GCN, Set Transformer, scorer
    training/             training.py, evaluate.py, pipeline.py, gpu_local.py, gpu_hpc.py
    testing/run_test.py   test saved models
scripts/                train_local.py, train_hpc.py, test.py, overnight.sh
experiments/            sweep.py (setups and hyperparameters), test_all.py, overnight.py, followup.py (14 arms)
analysis/               explain.py (relation ablation), sampled_eval.py (1 and 10 negatives per approval)
data_pipeline/          download_ot.py, build_kg.py, describe_graph.py, derive_kg.py
slurm/                  train.slurm, sweep.slurm, job.slurm, submit.sh, env.sh.example
data/Dataset_v3_pheno/  the built graph (49 MB)
checkpoints/            the best trained model
results/  docs/         tables, summaries, guides
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                       # CUDA, or the ROCm build for AMD (see requirements.txt)
pip install -r requirements.txt
pip install -e .                        # optional; scripts also work without it
```
Python 3.9 or newer. Run every command from the repository root.

## Quick start

**1. Check the shipped model on its held-out pairs** (copy it first so the original stays unchanged):
```bash
cp -r checkpoints/final_auto /tmp/final_auto_check
python scripts/test.py --run_dir /tmp/final_auto_check
```
Expected for seed 9 (main group): AUPRC 0.696, top 100 0.442, median rank about 168. A GPU gives
small differences from the run that produced the file.

**2. Explain predictions by switching off one kind of link at a time** (uses the shipped model):
```bash
python analysis/explain.py --sample 200 --pairs "ivacaftor,cystic fibrosis"
```
Results go to `runs/explain/`. The check must pass before any path is listed; see
[docs/README_followup.md](docs/README_followup.md).

**3. Train locally** (all 5 seeds; run again to resume):
```bash
python scripts/train_local.py --run_dir runs/local
python scripts/test.py --run_dir runs/local --summary_only
```
Add `--seeds 5 6 7 8 9` to match the reported seeds, `--help` for every option. The exact command
for the reported model is `python scripts/train_local.py --kg data/Dataset_v3_pheno --trial_pairs off
--drug_features --dropout 0.1 --negatives_all_drugs 0.25 --seeds 5 6 7 8 9 --run_dir runs/final_auto`.

**4. Train on a Slurm cluster** (one job per seed):
```bash
mkdir -p logs && cp slurm/env.sh.example env.sh      # edit the Python environment line
sbatch --array=5-9 slurm/train.slurm --run_dir runs/hpc --trial_pairs off --drug_features \
       --dropout 0.1 --negatives_all_drugs 0.25
```
Account, queue and GPU names are `#SBATCH` lines in the `.slurm` files; edit them for your cluster.
`slurm/submit.sh` takes `ACCOUNT=... QOS=...` for the follow-up experiments.

**5. Compare setups and hyperparameters, or run the follow-up arms:**
[docs/README_sweep.md](docs/README_sweep.md) and [docs/README_followup.md](docs/README_followup.md).

**6. Rebuild the graph from Open Targets** (about 1.4 GB download; the built graph is already in `data/`):
```bash
python data_pipeline/download_ot.py
python data_pipeline/build_kg.py --add phenotypes          # writes data/Dataset_v3_pheno
```
The `tissue` experiment arm needs `--add phenotypes tissues`.

## Reproducibility notes

- Seeds fix the split and the random draws. Repeating the same run on a GPU still differs by about
  0.007–0.022 in the combined score, so treat differences below about 0.01 as noise.
- The reported seeds 5–9 were not used to choose settings, but their test pairs partly overlap earlier rounds.
- A checkpoint belongs to one graph and one split: the loader checks a fingerprint of both.

## Sources

Open Targets Platform (release 26.09); Schlichtkrull et al. 2018 (R-GCN); Lee et al. 2019 (Set Transformer);
Wei et al. 2026 (KG-Bench). 
