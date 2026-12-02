# Architecture

```
knowledge graph ─▶ R-GCN ─▶ drug embeddings ─▶ Set Transformer (SAB, PMA) ─┐
                      └───▶ disease embedding ─────────────────────────────┴─▶ MLP ─▶ score
```

| Part | File | Notes |
|---|---|---|
| Graph encoder | `src/regimen/models/model.py` (`RGCNLayer`, `RGCNEncoder`) | One weight matrix per relation type, plus reverse relations; messages scaled by edge weight / neighbour count; an "unknown" vector per node type; drug structure (1,024-bit Morgan fingerprint + drug type) added to the drug vector |
| Set encoder | `model.py` (`SetTransformer`, `SAB`, `PMA`) | One attention block, then pooling with one learned seed. Every example in this study is a single drug |
| Scorer | `model.py` (`RegimenModel`) | MLP on the drug-set vector joined to the disease vector; returns a logit |
| Loading the graph | `src/regimen/data/load_kg.py` | Reads the parquet files in `data/<graph>/` |
| Splitting pairs | `src/regimen/data/split.py` | Random pair hold-out with blocking of related pairs |
| Training | `src/regimen/training/training.py` | Hide-and-ask steps, mixed negative sampling, early stopping on `combined` |
| Evaluation | `src/regimen/training/evaluate.py` | AUPRC and AUROC on pairs; full-catalogue ranks |

The design follows the project proposal ("An architecture for drug-combination repurposing", not
included in this repository). The closest published baseline is the R-GCN of KG-Bench (Wei et al.,
Bioinformatics, 2026), which was not re-run here.
