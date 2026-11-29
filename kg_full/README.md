```markdown
# kg_full.zip

Complete weighted knowledge graph built from Open Targets 26.09. No train/val/test split — the full graph is exported as-is. Intended for use with a custom R-GCN; the teammate is responsible for masking held-out edges during message passing.

## Files

| File | Description |
|---|---|
| `kg_full_nodes.parquet` | One row per node. Columns: `node_id`, `node_type` (drug/disease/gene), `name`, `idx` (integer index within node type) |
| `kg_full_edges.parquet` | One row per edge. Columns: `src_id`, `src_type`, `relation`, `dst_id`, `dst_type`, `weight`, `trial_ids`, `stage`, `stop_category`, `evidence_date`, `source`, `src_idx`, `dst_idx` |
| `kg_full_triples.tsv` | Tab-separated head / relation / tail / weight, one row per edge |
| `meta.json` | Relation definitions, weight scale, exclusion rules, and caveats |

## Nodes

| Type | Count |
|---|---|
| Drug | 13,674 |
| Disease | 16,658 |
| Gene | 60,605 |

## Relations

| Relation | Weight | Count | Source |
|---|---|---|---|
| `drug_treats_disease` | +1.0 | 10,074 | Approved indications |
| `drug_failed_disease` | −0.4 / −0.8 / −1.0 | 469 | TERMINATED trials, efficacy/futility stop only |
| `drug_stopped_safety_disease` | −0.4 / −0.8 / −1.0 | 92 | TERMINATED trials, safety stop only |
| `drug_targets_gene` | +1.0 | 6,886 | Mechanism of action |
| `disease_associated_gene` | 0.2–1.0 | 733,530 | OT associations, clinical sources excluded |
| `disease_subclass_of` | +1.0 | 27,541 | Disease ontology |
| `gene_interacts_gene` | 0–1.0 | 468,335 | OT interaction dataset |

Negative edge weights are graded by clinical phase: phase 2 = −0.4, phase 2/3 = −0.8, phase 3 and above = −1.0. Phase 1 and unknown stages are excluded. Only TERMINATED trials with an allowlisted stop reason produce a negative edge; admin, recruitment, unclear, and business reasons produce no edge. A pair that is approved never receives a failure edge.

`drug_stopped_safety_disease` is a tolerability outcome, not a lack-of-efficacy label. Keep it as a separate relation in the R-GCN.

## Usage notes

- No inverse relations or self-loops are included. Add them at load time.
- Edge weights are hand-set, not learned. An unweighted ablation is recommended as a baseline.
- Val and test drug-disease edges must be removed from the graph before message passing to avoid leakage.
- Use `disease_groups.parquet` (shipped separately alongside `pairs_final.parquet`) to construct splits. Diseases sharing a `group_id` are ontology-related and must go into the same fold.
- Provenance columns (`trial_ids`, `stage`, `stop_category`, `evidence_date`, `source`) are populated on failure and safety edges and null on all others.
```
