# Project overview: ranking drugs for diseases with a knowledge graph

One document that covers the whole project: the question, the data, the model, how it is trained and
tuned, how it is tested, how to explain a prediction, and how all of that supports suggesting an
existing drug for a new disease. Every number comes from the result files in `results/` (a
snapshot of the project on 2 December 2026). Where something is not finished or not checked, it says so.

Contents: [1 The idea](#1-the-idea) · [2 Data](#2-data) · [3 Model](#3-model) · [4 Training](#4-training) ·
[5 Settings](#5-settings-and-how-they-were-chosen) · [6 Testing](#6-how-the-model-is-tested) ·
[7 Results](#7-results) · [8 History](#8-how-the-project-got-here) · [9 Explanations](#9-explaining-a-prediction) ·
[10 Repurposing](#10-how-this-supports-drug-repurposing) · [11 Limits](#11-limits) ·
[12 Reproduce](#12-how-to-reproduce-it) · [13 Next steps](#13-open-items) · [14 Glossary](#14-glossary)

---

## 1. The idea

**Drug repurposing** means finding a new use for an existing drug. This project learns from what is
already known (which drugs are approved for which diseases, which genes a drug acts on, which genes
and pathways a disease involves) and **scores every drug for a disease**.

- **Input:** a disease, a drug (the design accepts a *set* of drugs), and a knowledge graph.
- **Output:** a score for the pair. For one disease, sorting all 10,734 drugs by score gives a ranked list.
- **Core claim tested:** if we hide some known approvals, does the model put those drugs near the top?

```
knowledge graph ─▶ R-GCN ─▶ drug embeddings ─▶ Set Transformer (SAB, PMA) ─┐
                      └───▶ disease embedding ─────────────────────────────┴─▶ MLP ─▶ score
```

Everything is pure PyTorch and runs on a laptop GPU (AMD or NVIDIA), on the CPU, or on a Slurm cluster.

## 2. Data

**Source.** Open Targets Platform, release 26.09, combined into one graph by `data_pipeline/build_kg.py`
(raw tables are downloaded by `download_ot.py`; the built graph is in `data/Dataset_v3_pheno/`).

**Size.** 70,104 nodes and about 5.2 million links.

| Node type | Count |
|---|---|
| disease (incl. symptoms, traits) | 33,446 |
| gene (stands for its protein) | 23,613 |
| drug (salts merged into the parent drug where Open Targets links them) | 10,734 |
| pathway (Reactome) | 2,311 |

| Link type | Links | Meaning | Use |
|---|---|---|---|
| `drug_treats_disease` | 10,152 | approved treatment | graph link and positive label |
| `drug_failed_disease` | 469 | trial stopped for lack of efficacy | graph link and negative label, weighted by phase |
| `drug_in_trials_disease` | 45,132 | in phase 2–3, not approved | stored; **not used** (see §8) |
| `drug_stopped_safety_disease` | 92 | trial stopped for safety | stored; not used |
| `drug_targets_gene` | 11,899 | mechanism of action | graph link |
| `disease_associated_gene` | 4,441,757 | evidence links gene to disease (score 0.2–1) | graph link, weighted |
| `disease_subclass_of` | 38,379 | narrower to broader disease | graph link; also used to block leaks |
| `gene_interacts_gene` | 469,103 | protein interaction (score 0.7–1) | graph link, weighted |
| `gene_in_pathway` | 50,017 | gene belongs to pathway | graph link |
| `disease_has_phenotype` | 147,977 | disease shows a symptom or sign | graph link |

**Drug structure.** 7,263 of 10,734 drugs have a chemical structure; it becomes a 1,024-bit Morgan
fingerprint plus the drug type (1,035 values). About 42% of drugs (4,545) have no links in the graph at all
once trial-in-progress and safety links are left out.

**Cleaning decisions.**
- Evidence derived from drugs or clinical records is **excluded** from the disease–gene scores (it would leak
  the answer); literature evidence remains and may mention drug studies. 18 evidence sources are kept.
- 85 approved pairs on diagnostic agents (contrast, imaging and test agents) were dropped.
- Diseases with at least 3 approved drugs that are not "vague" form the **main group** used for the headline
  result (a disease is vague if it is a symptom code, a measurement, or a very broad term).

**What the data looks like.** Very lopsided: the typical disease with any approval has 2 approved drugs;
"neoplasm" has 406. Of 1,307 diseases with an approval, 465 have exactly one. 10% of approved drugs hold 36%
of all approvals. Disease–gene links are 85% of all links.

**Splits.** Each seed hides a random 10% of drug–disease pairs for validation and 10% for testing
(spread evenly over diseases). For seed 5: 7,019 approved and 360 failed pairs to train on; 1,015 approved
and 47 failed each in validation and test, plus 4,873 random negatives in each. Training pairs that would give a
held-out pair away are **blocked**: the same drug on a parent or child disease, or a possible salt form of
the drug (1,103 approved and 15 failed pairs for seed 5). The split hides random **pairs**, not whole
disease areas.

## 3. Model

Defined in `src/regimen/models/model.py`; follows the project proposal.

1. **Graph encoder (R-GCN).** Each node starts from a learned vector (64 numbers). Two layers update every
   node from its neighbours:

   h_i^(l+1) = σ( W₀ h_i^(l) + Σ_r Σ_{j ∈ N_i^r} (|w_ij| / c_{i,r}) · W_r h_j^(l) )

   Each relation type r has its own weight matrix W_r (and an inverse relation, 15 matrices in total from
   8 relation types), |w_ij| is the evidence strength of a link and c_{i,r} the number of neighbours of that kind.
2. **Drug structure.** A drug's starting vector is its own vector plus a small network applied to its
   fingerprint: h_d⁽⁰⁾ = e_d + W₂ ReLU(W₁ x_d). During training the own vector of 20% of drugs with a structure
   is hidden (*drug-ID dropout*), so the structure has to carry them. A node with no visible link starts from a
   shared "unknown" vector of its type, in training as in testing.
3. **Set Transformer.** The vectors of the drugs in a regimen go through one self-attention block (SAB) and
   a pooling block with one learned seed (PMA), giving one vector z_D. **Every example so far is a single drug**,
   so the set encoder has nothing to combine; drug combinations are not tested.
4. **Scorer.** An MLP on [z_D ‖ h_c] (the pooled drug vector joined to the disease vector) returns a logit.
   The score is σ(logit).

About 4.8 million parameters, most of them the node vectors. Attention uses 4 heads.

## 4. Training

Code: `src/regimen/training/training.py`, run through `scripts/train_local.py` or `scripts/train_hpc.py`.

- **Hide-and-ask.** Each epoch is 10 steps. In each step one tenth of the training pairs is *asked about* and
  **removed from the graph for that step**, so the model cannot just look the answer up.
- **Wrong answers.** For each asked approved pair, 5 random drugs are drawn as negatives. Each is drawn from
  all drugs with probability α = 0.25, otherwise from drugs that have a training pair (pairs with any clinical
  record are never drawn). The share from all drugs matters because ranking scores every drug at test time.
- **Labels and loss.** Approved pairs are positives with weight 1. Failed pairs are negatives, weighted by
  trial phase (phase 3: 1.0, phase 2/3: 0.8, phase 2: 0.4). The weighted, class-balanced loss is

  L = −(1/N) Σ_i w_i [ β y_i log ŷ_i + (1 − y_i) log(1 − ŷ_i) ],  β = Σ w_i(1 − y_i) / Σ w_i y_i

- **Optimiser.** AdamW, learning rate 0.003, weight decay 0.001, gradient clipping 5.
- **Choosing the best epoch and stopping.** Every 5 epochs the model is scored on validation. The score
  `combined` is the mean of the main-group AUPRC and the share of true drugs in the top 100. Training stops after
  10 validations in a row without a gain of 0.002 (never before epoch 50, never after 300). The best epoch is saved
  as `best.pt`; `last.pt` lets a stopped run resume.
- **Compute.** A run takes about 10–16 minutes on the laptop GPU with about 5.3 GB of memory. Embedding size 128
  and 3 layers did not fit the 8 GB laptop GPU; they were tried on the cluster (§7).

## 5. Settings and how they were chosen

The defaults in `src/regimen/config.py` are the settings of the final model.

| Setting | Value | | Setting | Value |
|---|---|---|---|---|
| Graph | `Dataset_v3_pheno` | | Embedding size | 64 |
| Trial pairs | off | | R-GCN layers | 2 |
| Drug structure features | on | | Set Transformer | 1 SAB, 4 heads |
| Drug-ID dropout | 0.2 | | Dropout | 0.1 |
| Negatives per approval | 5 (25% from all drugs) | | Learning rate / weight decay | 0.003 / 0.001 |
| Steps per epoch | 10 | | Early stopping | patience 10, min delta 0.002, 50–300 epochs |

**How they were chosen (validation data only, seeds 0 and 1; `results/overnight_results.md`).** First five
data setups, then one hyperparameter at a time, then the good changes together. `combined` = mean of AUPRC and top-100 share.

| Setup | combined | Failed AUROC | Top-50 precision (all diseases) |
|---|---|---|---|
| **no trial pairs (chosen)** | **0.532** | 0.69 | 94% |
| + tissue links | 0.525 | 0.72 | 98% |
| trial pairs as graph links | 0.511 | 0.70 | 99% |
| no drug features | 0.504 | 0.72 | 98% |
| trial pairs as weak positives | 0.497 | **0.44** | **31%** |

Hyperparameters on the chosen setup: 25% negatives from all drugs and dropout 0.1 together gave 0.562 (+0.030);
embedding size 32 was worse (0.462); learning rate 0.01 collapsed (0.371); dropout 0.35, 10 negatives and weight
decay 0.0001 were worse or noise. Across the 20 settings tried, the order on validation matched the order on test
(rank correlation 0.96).

## 6. How the model is tested

Code: `src/regimen/training/evaluate.py` and `src/regimen/testing/run_test.py`. Test pairs are scored once
per model.

- **Pair view.** Can the model tell held-out approved pairs from held-out failed pairs and random pairs?
  **AUPRC** (primary), AUROC, precision at K. The random negatives are 5 per approval (about 1 positive in 6 in
  the main group).
- **Ranking view.** For a disease, every drug is scored; we record where each held-out approved drug lands
  among all 10,734 (other known approvals are removed from the list). **Top-10 / top-100 share, MRR** (mean of
  1 ÷ rank) and **median rank**. Drugs with no links and no structure are placed last.
- **Popularity list.** A model-free reference that ranks drugs by their number of training approvals.
  It is the baseline that was actually measured.
- **Groups.** Main (3+ approved drugs, not vague; the headline), all diseases, 5 or more, 1–2 approved drugs,
  vague terms, drugs with and without links, approved-versus-failed.
- **Seeds.** Five seeds, each with its own split. The reported seeds (5–9) were not used to choose settings,
  but their test pairs partly overlap earlier rounds, so this is a second round of testing.

## 7. Results

**Final test result** (5 new splits, mean ± standard deviation; main group):

| Measure | Model | Popularity list |
|---|---|---|
| AUPRC (5 random negatives per approval) | **0.672 ± 0.019** | 0.314 ± 0.009 |
| AUROC | **0.868 ± 0.011** | 0.558 ± 0.014 |
| True drug in top 10 | **14.8 ± 1.5%** | 5.7 ± 0.6% |
| True drug in top 100 (of 10,734) | **39.7 ± 3.4%** | 14.3 ± 0.9% |
| MRR | **0.080 ± 0.010** | 0.048 ± 0.009 |
| Median rank | **233 ± 54** | 1,541 ± 162 |
| Approved vs failed, AUROC | 0.74 ± 0.04 | |

The model beats the popularity list on AUPRC, top 10, top 100, MRR and median rank in all 5 seeds. Other groups
(top 100, model vs popularity): all diseases 36.0% vs 12.3%; 1–2 approved drugs 22.3% vs 10.6%; vague terms
31.2% vs 8.1%. Precision of the 50 highest-scored pairs across all diseases is 96% (popularity 81%).

**By seed.** Top 100: 39.1, 40.9, 39.8, 34.7, 44.2%. **Seed 9 is the best checkpoint** (validation combined
0.596; test AUPRC 0.696, top 100 44.2%, median rank 168, approved-vs-failed 0.786) and is the one shipped in
`checkpoints/`. Quote the 5-seed mean as the result: seed 9 may have had an easier split.

**Where the model is weak.** About 17% of held-out approvals are on drugs with no links; for them the top-100
rate is 15.4% (median rank 1,620). Approved-vs-failed is only moderate. Scores are not probabilities: 89% of
top-20 scores are 0.97 or higher, so use ranks.

**Baseline.** The closest published model is the R-GCN of KG-Bench (Wei et al., Bioinformatics, 2026; same data
source), which reports AUC 0.91 and average precision 0.917 on its own time-based split with 1:1 negatives. Those
numbers are **not comparable** with ours (different graph, split and negative ratio) and the baseline was not
re-run. The figures quoted come from the project proposal and a search summary of the journal abstract and
should be checked against the journal paper before being cited.

**Follow-up experiments** (14 arms trained on a cluster, validation only; `results/followup_partial_report.md`,
partial: 29 of 70 runs). None has been accepted, so the published model is unchanged. So far: removing the drug
structure features hurts (−0.039 ± 0.009 in combined; the features help); an embedding of 192 is clearly worse;
4 layers did not help; replacing the Set Transformer by simple averaging scored +0.015 ± 0.010, so there is no
sign the Set Transformer helps on single drugs. The other arms had not finished.

## 8. How the project got here

| Round | Change | Outcome |
|---|---|---|
| Run 1 | First model | Median rank 7,827; all negatives drawn from drugs with a record |
| Run 2 | Wrong answers from all drugs, unknown vectors in training, drugs with no links ranked last | Same graph and held-out pairs: top-100 15.8% → 26.8%, median rank 7,827 → 663; AUROC on pairs fell 0.822 → 0.802. The ranking rule was first noticed on test pairs |
| Run 3 | Rebuilt graph, trial pairs as weak positives, drug structure | Two faults: approved-vs-failed fell to 0.44 and only 30% of the 50 top pairs were right |
| Fix | Trial pairs removed as positives | Faults gone (0.69 / 94% on the same graph). Likely reason: every failed drug had also been trialled, so the model learned "looks trialled" = works |
| Overnight | Setups and hyperparameters on validation, then 5 new seeds | The final settings above |

## 9. Explaining a prediction

A trained model is a black box; the explanation tool asks it **what it would have said without one kind of link**.
Code: `analysis/explain.py`. It reads a finished model and trains nothing.

1. For a drug–disease pair, take the links that feed the drug's and the disease's vectors (two hops, as the model
   has two layers).
2. Remove one **relation type** there (for example all drug–gene links), score the pair again, and note how far the
   drug's rank moves.
3. The type whose removal moves the rank most is that pair's **top** relation.
4. **Faithfulness check, before anything is trusted.** On 200 validation pairs, all four must hold, each in 95% of
   bootstrap resamples: keeping only the top type beats an emptied neighbourhood; removing it lowers AUPRC; and it
   beats a randomly chosen type in both.
5. Only if the check passes are example connections (drug–gene–disease, drug–gene–phenotype–disease) listed in
   `paths.csv`. They illustrate which connections of the important types exist; the model does not reason path by path.

**Outputs** (`runs/explain/<model>_seed<k>/`): `report.md`, `check.json`, `relation_effects.csv`, `paths.csv`.

**Status.** Built and run once as a smoke test on seed 5 with 20 validation pairs: the check passed, but 20 pairs
is too few to count. For ivacaftor in cystic fibrosis (rank 10 of 10,734 with the full graph), removing the disease
hierarchy moved it to 287, the drug–gene links to 182, disease–gene links to 82 and pathway links to 55. The
hierarchy was the top type for 8 of the 20 pairs, which may mean the model borrows from drugs approved for parent
diseases. **The full 200-pair run on the shipped model has not been done**, so there are no explanation results to
cite yet: `python analysis/explain.py --seed 9`.

## 10. How this supports drug repurposing

**The logic.** A repurposing candidate is a drug with no recorded use for a disease that the model nevertheless
ranks high. We cannot test that directly (the truth is unknown), so we test a stand-in: hide real approvals, then
check whether the model brings them back near the top. It does so for about 4 in 10 held-out approvals (top 100 of
10,734), against about 1 in 7 for a popularity list. That is evidence the scores carry real signal.

**Producing candidates.** `scripts/test.py` writes a `top_drugs.csv` per seed: the top 20 drugs for each
test disease with their score and a `record` column (train/val/test treats, failed, blocked, or `no record`). In
seed 9, 502 diseases are listed and 7,763 of 10,040 rows are `no record`: those are the candidate leads. Within each
list, the already-known approvals are also visible, so you can see whether the model recovers what is known.

**A suggested workflow.**
1. Choose a disease; take its ranked list and keep the high-ranked `no record` drugs.
2. Run `analysis/explain.py --pairs "drug,disease"` to see which kinds of link the score relies on.
3. Check the evidence yourself: a score rests on links in a graph, not on any trial or mechanism proof.
4. Treat the result as a **lead to investigate**, never as evidence that the drug works.

**What it does not show.** It is a retrospective test on already-known approvals. There is no prospective
validation, no check of safety, dose or mechanism, and the scores are not probabilities. A dedicated command to
score an arbitrary new drug–disease pair outside the test lists does not exist yet; `explain.py --pairs` scores
named pairs inside the saved split.

## 11. Limits

- Random pair split, not new disease areas or new drugs; test pairs partly overlap earlier rounds.
- Only single drugs were used, so the Set Transformer's purpose (drug combinations) is untested, and averaging
  looks at least as good so far.
- Failed-trial labels are few (469), so approved-vs-failed numbers are noisy.
- Settings were chosen on two seeds; repeat GPU runs differ by 0.007–0.022, so differences of about 0.01 are noise.
- Disease–gene scores keep literature evidence, which may mention drug studies.
- The published baseline was not re-run.

## 12. How to reproduce it

```bash
pip install -r requirements.txt && pip install -e .
python scripts/train_local.py --seeds 5 6 7 8 9 --run_dir runs/final_auto      # defaults = final model
python scripts/test.py --run_dir runs/final_auto                               # test metrics, top_drugs.csv
python analysis/explain.py --seed 9                                            # explanations (shipped or trained model)
```
Slurm: `sbatch --array=5-9 slurm/train.slurm --run_dir runs/hpc`. Setups and tuning: `docs/README_sweep.md`.
Follow-up arms and explanations: `docs/README_followup.md`. Rebuilding the graph: `data_pipeline/`. Verified: the
shipped checkpoint re-tests to its saved numbers, and one seeded training epoch gives the same loss as the original
code (1.1248215).

## 13. Open items

- Full explanation run on the shipped model (`analysis/explain.py --seed 9`) and a second seed.
- Finish the 14 follow-up arms (41 runs left at the snapshot) and confirm any accepted arm on new seeds.
- Re-run the KG-Bench baseline on our splits for a fair comparison (not done).
- A small command to score any new drug–disease pair, and a test that holds out whole disease areas.

## 14. Glossary

| Term | Meaning |
|---|---|
| Knowledge graph | Nodes (diseases, genes, drugs, pathways) joined by typed links |
| R-GCN | Graph network with a separate weight matrix for each type of link |
| Set Transformer | Attention model that pools a set of vectors into one |
| Embedding / vector | The short list of numbers the model keeps for a node |
| Approved pair | A drug approved for a disease; the positive label |
| Failed pair | A trial stopped because the drug did not work; a negative label |
| Hide-and-ask | Remove the pair being predicted from the graph while predicting it |
| AUPRC | Area under the precision–recall curve; higher is better; primary pair metric |
| AUROC | How well approved pairs are ranked above others (0.5 = chance) |
| Top-100 share / hits@100 | Share of held-out approvals whose drug is in the top 100 for the disease |
| MRR | Mean of 1 ÷ rank of the true drug |
| Popularity list | Drugs ranked by number of approvals, no model |
| Combined | Mean of main-group AUPRC and top-100 share; picks the best epoch |
| Relation ablation | Remove one link type and see how a prediction changes |
