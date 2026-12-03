# Disease-conditioned drug ranking with a knowledge graph

Given a disease, rank all drugs in a biomedical knowledge graph so that drugs that really treat it
come first. A relational graph network (R-GCN) reads the graph, a Set Transformer pools the drug(s),
and a small network scores each disease-drug pair. The graph is built from Open Targets (release 26.09).

This page is a short overview. **Installation, quick start, training commands and full results are in
the [detailed README](Final%20Submission/README.md).**

# What's in this repository

| Folder / file | What it contains |
|---|---|
| [`Final Submission/`](Final%20Submission/) | The final code, trained checkpoint, results and docs. **Start here to run anything.** Its [README](Final%20Submission/README.md) covers installation and usage. |
| [`kg_full/`](kg_full/) | The complete knowledge graph, exported with no train/val/test split. Described below. |
| [`preprocessing/`](preprocessing/) | All versions of preprocessing done on Open Targets |
| [`latest_complete/`](latest_complete/) | model code | 
| [`LLM_Try/`](LLM_Try/) | llm parsing and aact extraction for labelling and justification |
| [`pairs_final.parquet`](pairs_final.parquet) | The final drug-disease pairs used to build splits. |
| [`disease_groups.parquet`](disease_groups.parquet) | Disease groupings for splitting (see below). |

## Headline results

Test results on 5 random-pair splits (seeds 5-9), mean ± standard deviation, for diseases with 3 or
more approved drugs. The baseline is a popularity list that ranks drugs by number of approvals.

| Measure | Model | Popularity list |
|---|---|---|
| AUPRC (5 random negatives per approval) | 0.672 ± 0.019 | 0.314 ± 0.009 |
| AUROC | 0.868 ± 0.011 | 0.558 ± 0.014 |
| True drug in top 10 | 14.8 ± 1.5% | 5.7 ± 0.6% |
| True drug in top 100 | 39.7 ± 3.4% | 14.3 ± 0.9% |

A top-ranked new pair is a lead to check, not evidence that the drug works. Limitations, further
measures and how the setup was chosen are in the [detailed README](final_submission/README.md#results).

## The knowledge graph

The graph is weighted and links drugs, diseases and genes. It is provided in full; held-out
drug-disease edges must be masked during message passing to avoid leakage.

| Node type | Count |
|---|---|
| Drug | 13,674 |
| Disease | 16,658 |
| Gene | 60,605 |

| Relation | Weight | Count | Source |
|---|---|---|---|
| `drug_treats_disease` | +1.0 | 10,074 | Approved indications |
| `drug_failed_disease` | -0.4 / -0.8 / -1.0 | 469 | Terminated trials, efficacy or futility stop |
| `drug_stopped_safety_disease` | -0.4 / -0.8 / -1.0 | 92 | Terminated trials, safety stop |
| `drug_targets_gene` | +1.0 | 6,886 | Mechanism of action |
| `disease_associated_gene` | 0.2 to 1.0 | 733,530 | Open Targets associations (clinical sources excluded) |
| `disease_subclass_of` | +1.0 | 27,541 | Disease ontology |
| `gene_interacts_gene` | 0 to 1.0 | 468,335 | Open Targets interactions |

**Files:** `kg_full_nodes.parquet` (one row per node), `kg_full_edges.parquet` (one row per edge, with
provenance columns), `kg_full_triples.tsv` (head / relation / tail / weight) and `meta.json` (relation
definitions, weight scale, exclusion rules, caveats).

**Key points about the graph:**

- Failure edges are graded by trial phase: phase 2 = -0.4, phase 2/3 = -0.8, phase 3 and above = -1.0.
  Phase 1 and unknown stages are excluded, and an approved pair never gets a failure edge.
- `drug_stopped_safety_disease` is a tolerability outcome, not a lack-of-efficacy label, so it is
  kept as a separate relation.
- No inverse relations or self-loops are stored; add them at load time.
- Edge weights are hand-set, not learned. An unweighted ablation is a sensible baseline.
- Diseases sharing a `group_id` in `disease_groups.parquet` are ontology-related and must go into the
  same fold when building splits.

## Getting started

Installation, running the shipped model, training locally or on Slurm, and rebuilding the graph are
all covered in the [detailed README](Final%20Submission/README.md#install). For the full explanation of
data, model and training, see [detailed README](Final%20Submission/README.md).**

## Sources

Open Targets Platform (release 26.09); Schlichtkrull et al. 2018 (R-GCN); Lee et al. 2019 (Set
Transformer); Wei et al. 2026 (KG-Bench).
