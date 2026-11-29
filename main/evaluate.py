"""
Metrics, used for validation (training.py) and testing (test.py).

Two views of the same model:
    pairs    can it tell held-out approved pairs from held-out failed and random pairs?
             AUPRC (primary), AUROC, precision@K, recall@K
    ranking  "which drugs treat this disease?": every drug is scored for the disease and
             we record where each held-out approved drug lands. Other known approvals are
             removed from the list, and drugs with no edges at all are placed last.
             MRR, hits@K, median rank.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import config as hp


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
def model_scorer(model, node_emb: torch.Tensor, has_edges: torch.Tensor, chunk: int = hp.EVAL_CHUNK):
    """
    Scores all drugs for one disease. Each drug is pooled once and reused for every disease.

    has_edges: bool, one per drug. A drug with no edge in the graph is placed below all
    others (tied with the rest of them): they share one "unknown" embedding, so the model
    knows nothing that could recommend one of them.
    """
    has_edges = has_edges.cpu()
    drugs = torch.arange(len(has_edges), device=node_emb.device).unsqueeze(1)
    pooled = torch.cat([model.pool(node_emb, block, torch.zeros_like(block, dtype=torch.bool))
                        for block in drugs.split(chunk)])

    @torch.no_grad()
    def score_disease(disease: int) -> torch.Tensor:
        vec = node_emb[disease]
        scores = torch.cat([model.score_pooled(block, vec.expand(len(block), -1))
                            for block in pooled.split(chunk)]).cpu()
        return scores.masked_fill(~has_edges, float("-inf"))

    return score_disease


@torch.no_grad()
def evaluate_split(model, data, split: str, emb_index: torch.Tensor,
                   max_diseases: Optional[int] = None, seed: int = 0, top_k: int = 0, chunk: int = hp.EVAL_CHUNK) -> dict:
    """
    -> {"metrics": pair and ranking metrics, "scores": probability per pair,
        "ranks", "rank_rows", "top"}
    """
    model.eval()
    device = emb_index.device
    node_emb = model.encode_graph(data.eval_graph(), emb_index)
    pairs = data.pairs(split).to(device)
    logits = torch.cat([
        model.score(node_emb, *(t[start:start + chunk] for t in pairs.inputs))
        for start in range(0, len(pairs), chunk)
    ])
    scores = torch.sigmoid(logits).cpu().numpy()
    held, known = data.ranking_pairs(split)
    has_edges = emb_index[:data.num_drugs] < data.num_nodes
    ranks, rows, top = filtered_ranks(model_scorer(model, node_emb, has_edges, chunk),
                                      held, known, max_diseases, seed, top_k)
    metrics = {**pair_metrics(pairs.labels.cpu().numpy(), logits.cpu().numpy()), **ranking_metrics(ranks)}
    return {"metrics": metrics, "scores": scores, "ranks": ranks, "rank_rows": rows, "top": top}
