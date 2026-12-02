# Knowledge graph overview

Built from Open Targets by `Dataset Creation/build_kg.py` (`Dataset_v3_pheno/`). This file and its
pictures are made by `Dataset Creation/describe_graph.py`.

**Total:** 70,104 nodes of 4 types, 5,214,977 edges of 10 types.
The safety edge type is stored but not used in training.

## Schema

![Schema of the knowledge graph](schema.png)

Arrows show the direction stored in the file. At load time the model also adds the reverse of
every edge type, so information flows both ways.

## Node types

| Type | Count | What it is | Example (best connected) |
|---|---|---|---|
| `drug` | 10,734 | A medicine or tested molecule (salts merged into the parent where Open Targets links them) | `CHEMBL88` (CYCLOPHOSPHAMIDE ANHYDROUS) |
| `disease` | 33,446 | A disease, symptom, phenotype or trait term | `MONDO_0005070` (neoplasm) |
| `gene` | 23,613 | A human gene; it also stands for the protein it makes | `ENSG00000146648` (EGFR) |
| `pathway` | 2,311 | A Reactome biological pathway | `R-HSA-6798695` (Neutrophil degranulation) |

Node columns: `node_id`, `node_type`, `name`, `idx`; drugs also have `smiles` and `drug_type`;
diseases have `vague` (13,984 marked as symptom, measurement or very broad).

**Drug features:** 7,263 of 10,734 drugs have a structure fingerprint (from SMILES).
These are attached to drug nodes; they are not separate nodes or edges.

## Edge types

| Relation | From → to | Edges | Meaning |
|---|---|---|---|
| `drug_treats_disease` | drug → disease | 10,152 | Approved treatment |
| `drug_failed_disease` | drug → disease | 469 | Trial stopped for lack of efficacy |
| `drug_in_trials_disease` | drug → disease | 45,132 | In phase 2 or 3 trials, not approved |
| `drug_stopped_safety_disease` | drug → disease | 92 | Trial stopped for safety |
| `drug_targets_gene` | drug → gene | 11,899 | Mechanism of action: the drug acts on this gene's product |
| `disease_associated_gene` | disease → gene | 4,441,757 | Evidence links the gene to the disease (no drug evidence) |
| `disease_subclass_of` | disease → disease | 38,379 | Narrower disease to broader disease |
| `gene_interacts_gene` | gene → gene | 469,103 | The two proteins interact |
| `gene_in_pathway` | gene → pathway | 50,017 | The gene belongs to the pathway |
| `disease_has_phenotype` | disease → disease | 147,977 | The disease shows this phenotype (a symptom or sign) |

| Relation | Weight | Open Targets table | Use in training |
|---|---|---|---|
| `drug_treats_disease` | 1 | `clinical_indication` | Training edge and positive example; some hidden for validation and test |
| `drug_failed_disease` | -1.0, -0.8, -0.4 by phase | `clinical_report` | Training edge and negative example; some hidden for validation and test |
| `drug_in_trials_disease` | 0.3 / 0.2 / 0.05 for phase 3 / 2-3 / 2 | `clinical_indication` | Set by `TRIAL_PAIRS`: graph edge only (default), unused, or also a weak positive; never tested |
| `drug_stopped_safety_disease` | -1.0, -0.8, -0.4 by phase | `clinical_report` | **Skipped** by the loader |
| `drug_targets_gene` | 1 | `drug_mechanism_of_action` | Graph edge |
| `disease_associated_gene` | association score, 0.2 to 1 | `association_by_datasource_direct` | Graph edge |
| `disease_subclass_of` | 1 | `disease` | Graph edge; also used to block related pairs |
| `gene_interacts_gene` | interaction score, 0.7 to 1 | `interaction` | Graph edge, both directions |
| `gene_in_pathway` | 1 | `target` | Graph edge |
| `disease_has_phenotype` | 1 | `disease_phenotype` | Graph edge |

## A real example

![Part of the graph around one disease](example.png)

This shows only a handful of the connections of **cystic fibrosis**, chosen to be readable.
The full graph is far too large to draw.

## What is not in the graph

- No separate protein nodes: a gene stands for its protein.
- No chemical compounds other than drugs.
- Reasons for stopped trials are edge columns (`stop_category`, `why_stopped`), not nodes.
