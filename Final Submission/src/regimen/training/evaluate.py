"""
Metrics, used for validation (training.py) and testing (test.py).

Two views of the same model:
    pairs    can it tell held-out approved pairs from held-out failed and random pairs?
             AUPRC (primary), AUROC, precision@K, recall@K
    ranking  "which drugs treat this disease?": every drug is scored for the disease and
             we record where each held-out approved drug lands. Other known approvals are
             removed from the list. Drugs the model knows nothing about (no edges and no
             structure features) are placed last.
             MRR, hits@K, median rank.
Both are reported over all diseases and for groups of diseases (see test.py).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from regimen import config as hp


def pair_metrics(labels, scores, ks=(10, 50, 100)) -> dict:
    y, s = np.asarray(labels), np.asarray(scores)
    out = {"n": int(len(y)), "positives": int(y.sum())}
    if y.sum() == 0 or y.sum() == len(y):
        return {**out, "auprc": float("nan"), "auroc": float("nan")}
    out["auprc"] = float(average_precision_score(y, s))
    out["auroc"] = float(roc_auc_score(y, s))
    order = np.argsort(-s, kind="stable")
    for k in ks:
        top = min(k, len(y))
        hits = y[order[:top]].sum()
        out[f"p@{k}"], out[f"r@{k}"] = float(hits / top), float(hits / y.sum())
    return out


def add_combined(metrics: dict) -> dict:
    """Adds "combined": the average of AUPRC and hits@100, one number for both views."""
    if "auprc" in metrics and "hits@100" in metrics:
        metrics["combined"] = 0.5 * (metrics["auprc"] + metrics["hits@100"])
    return metrics


def ranking_metrics(ranks: np.ndarray, ks=(10, 50, 100)) -> dict:
    if len(ranks) == 0:
        return {"ranked": 0}
    out = {"ranked": int(len(ranks)), "mrr": float(np.mean(1 / ranks)), "median_rank": float(np.median(ranks))}
    out.update({f"hits@{k}": float(np.mean(ranks <= k)) for k in ks})
    return out


def filtered_ranks(score_disease: Callable[[int], torch.Tensor], held, known,
                   max_diseases: Optional[int] = None, seed: int = 0, top_k: int = 0):
    """
    score_disease(disease id) -> scores of all drugs (CPU).
    held, known: (drug ids, disease ids) arrays. `max_diseases` ranks a fixed random subset.
    -> (ranks, row in `held` of each rank, {disease: (top drug ids, top scores)})
    Rank 1 is best; tied drugs share the middle rank.
    """
    held_drug, held_disease = held
    known_drug, known_disease = known
    diseases = np.unique(held_disease)
    if max_diseases and len(diseases) > max_diseases:
        diseases = np.sort(np.random.RandomState(seed).choice(diseases, max_diseases, replace=False))

    def group(values, keys):
        order = np.argsort(keys, kind="stable")
        unique, start = np.unique(keys[order], return_index=True)
        return dict(zip(unique.tolist(), np.split(values[order], start[1:])))

    held_rows = group(np.arange(len(held_drug)), held_disease)
    known_drugs = group(known_drug, known_disease)
    ranks, rows, top = [], [], {}
    for disease in diseases.tolist():
        scores = score_disease(disease)
        others = torch.ones(len(scores), dtype=torch.bool)
        others[torch.from_numpy(known_drugs[disease])] = False
        rest = scores[others]
        for row in held_rows[disease].tolist():
            own = scores[held_drug[row]]
            ranks.append(1 + int((rest > own).sum()) + 0.5 * int((rest == own).sum()))
            rows.append(row)
        if top_k:
            values, drugs = scores.topk(min(top_k, len(scores)))
            top[disease] = (drugs.numpy(), values.numpy())
    return np.array(ranks, dtype=float), np.array(rows, dtype=np.int64), top


@torch.no_grad()
def model_scorer(model, node_emb: torch.Tensor, informative: torch.Tensor, chunk: int = hp.EVAL_CHUNK):
    """
    Scores all drugs for one disease. Each drug is pooled once and reused for every disease.

    informative: bool, one per drug: it has an edge in the graph, or features the model
    uses. The others are placed below all of these (tied among themselves): they share one
    "unknown" embedding, so the model knows nothing that could recommend one of them.
    """
    informative = informative.cpu()
    drugs = torch.arange(len(informative), device=node_emb.device).unsqueeze(1)
    pooled = torch.cat([model.pool(node_emb, block, torch.zeros_like(block, dtype=torch.bool))
                        for block in drugs.split(chunk)])

    @torch.no_grad()
    def score_disease(disease: int) -> torch.Tensor:
        vec = node_emb[disease]
        scores = torch.cat([model.score_pooled(block, vec.expand(len(block), -1))
                            for block in pooled.split(chunk)]).cpu()
        return scores.masked_fill(~informative, float("-inf"))

    return score_disease


@torch.no_grad()
def evaluate_split(model, data, split: str, emb_index: torch.Tensor,
                   max_diseases: Optional[int] = None, seed: int = 0, top_k: int = 0, chunk: int = hp.EVAL_CHUNK) -> dict:
    """
    -> {"metrics": pair and ranking metrics over all diseases,
        "metrics_main": the same for the main disease group (data.disease_groups),
        "scores": probability per pair, "logits", "ranks", "rank_rows", "top"}
    """
    model.eval()
    device = emb_index.device
    features = data.drug_features if model.config.drug_feature_dim else None
    if features is not None:
        features = features.to(device)
    node_emb = model.encode_graph(data.eval_graph(), emb_index, features)
    pairs = data.pairs(split).to(device)
    logits = torch.cat([
        model.score(node_emb, *(t[start:start + chunk] for t in pairs.inputs))
        for start in range(0, len(pairs), chunk)
    ])
    scores = torch.sigmoid(logits).cpu().numpy()
    held, known = data.ranking_pairs(split)
    informative = (emb_index[:data.num_drugs] < data.num_nodes).cpu()
    if features is not None:
        informative = informative | data.has_structure
    ranks, rows, top = filtered_ranks(model_scorer(model, node_emb, informative, chunk),
                                      held, known, max_diseases, seed, top_k)
    labels, logits = pairs.labels.cpu().numpy(), logits.cpu().numpy()
    metrics = add_combined({**pair_metrics(labels, logits), **ranking_metrics(ranks)})
    main = data.disease_groups(pairs.disease_idx.cpu())["main"]
    main_ranks = ranks[data.disease_groups(held[1][rows])["main"]]
    metrics_main = add_combined({**pair_metrics(labels[main], logits[main]), **ranking_metrics(main_ranks)})
    return {"metrics": metrics, "metrics_main": metrics_main, "scores": scores, "logits": logits,
            "ranks": ranks, "rank_rows": rows, "top": top}
