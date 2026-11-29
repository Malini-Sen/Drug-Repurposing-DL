"""
Splits the drug-disease pairs of a loaded knowledge graph into train / val / test, and
builds what training and testing need from that split. No training here.

A pair is a treats edge (label 1) or a failed edge (label 0, weight |w|).
    val, test   held-out pairs: never edges in the graph
    blocked     training pairs removed because the same drug is held out for a parent or
                child disease (otherwise the answer is almost visible)
    train       everything else: edges in the graph, and training questions
Val and test also get random negatives (drug-disease pairs with no record), because there
may be few failed pairs. Every other edge of the graph is used in full.

Check a split:  python split.py kg_full.zip --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch

import config as hp
from load_kg import (DEFAULT_KG, FAILED, NODE_TYPES, PAIR_RELATIONS, RELATIONS, SYMMETRIC_RELATIONS, TREATS,
                     KnowledgeGraph, load_kg)
from model import ModelConfig, RelationalGraph

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 0
    val_frac: float = hp.VAL_FRAC
    test_frac: float = hp.TEST_FRAC
    eval_negatives: int = hp.EVAL_NEGATIVES    # random negatives per held-out positive, for val and test
    block_related: bool = hp.BLOCK_RELATED     # remove training pairs on parent / child diseases of held-out pairs


# ----------------------------------------------------------------------------- making a split
def _take_fraction(order: np.ndarray, fraction: float, offset: float) -> np.ndarray:
    """Marks evenly spaced positions along `order`, `fraction` of them in total."""
    step = np.floor(np.arange(len(order) + 1) * fraction + offset)
    return order[np.diff(step) > 0]


def _ancestors(parents: dict, node: int, cache: dict) -> set:
    if node not in cache:
        found, stack = set(), list(parents.get(node, ()))
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(parents.get(current, ()))
        found.discard(node)
        cache[node] = found
    return cache[node]


def make_split(kg: KnowledgeGraph, config: SplitConfig) -> pd.DataFrame:
    """-> table with drug_id, disease_id, label, weight, source, split. Same config, same table."""
    if not (config.val_frac > 0 and config.test_frac > 0 and config.val_frac + config.test_frac < 1):
        raise ValueError("val_frac and test_frac must be positive and sum to less than 1")
    rng = np.random.RandomState(config.seed)
    drug, disease, label, weight = [], [], [], []
    for relation, value in ((TREATS, 1), (FAILED, 0)):
        src, dst, w = (t.numpy() for t in kg.edges[relation])
        drug.append(src), disease.append(dst), weight.append(np.abs(w))
        label.append(np.full(len(src), value))
    pairs = pd.DataFrame({"drug": np.concatenate(drug), "disease": np.concatenate(disease),
                          "label": np.concatenate(label), "weight": np.concatenate(weight)})
    pairs = pairs.sort_values(["drug", "disease"], kind="stable").reset_index(drop=True)
    split = np.full(len(pairs), "train", dtype=object)

    # treats and failed separately; within each, spread evenly over the diseases
    for value in (1, 0):
        rows = np.flatnonzero(pairs["label"].to_numpy() == value)
        order = rows[np.lexsort((rng.random_sample(len(rows)), pairs["disease"].to_numpy()[rows]))]
        test = _take_fraction(order, config.test_frac, rng.random_sample())
        rest = order[~np.isin(order, test)]
        val = _take_fraction(rest, config.val_frac / (1 - config.test_frac), rng.random_sample())
        split[test], split[val] = "test", "val"

    drugs, diseases = pairs["drug"].to_numpy(), pairs["disease"].to_numpy()
    if config.block_related:
        child, parent, _ = (t.numpy() for t in kg.edges["disease_subclass_of"])
        parents: dict = {}
        for c, p in zip(child.tolist(), parent.tolist()):
            parents.setdefault(c, []).append(p)
        cache: dict = {}
        held = split != "train"
        held_pairs = set(zip(drugs[held].tolist(), diseases[held].tolist()))
        above_held = {(d, a) for d, c in held_pairs for a in _ancestors(parents, c, cache)}
        for row in np.flatnonzero(~held):
            d, c = int(drugs[row]), int(diseases[row])
            if (d, c) in above_held or any((d, a) in held_pairs for a in _ancestors(parents, c, cache)):
                split[row] = "blocked"
    pairs["split"] = split
    pairs["source"] = np.where(pairs["label"] == 1, "treats", "failed")

    # random negatives for val and test: drugs that have at least one drug-disease record,
    # so that "has any record" does not by itself separate them from positives
    n = kg.num_nodes
    pool = np.unique(drugs)
    known = np.unique(drugs * n + diseases)
    extra = []
    for name in ("val", "test"):
        asked = pairs.loc[(pairs["split"] == name) & (pairs["label"] == 1), "disease"].to_numpy()
        asked = np.repeat(asked, config.eval_negatives)
        if len(asked) == 0:
            continue
        keys = rng.choice(pool, len(asked)) * n + asked
        keys = pd.unique(keys[~np.isin(keys, known)])
        extra.append(pd.DataFrame({"drug": keys // n, "disease": keys % n, "label": 0, "weight": 1.0,
                                   "split": name, "source": "random"}))
        known = np.union1d(known, keys)  # val and test negatives stay distinct
    pairs = pd.concat([pairs] + extra, ignore_index=True)
    return pd.DataFrame({
        "drug_id": kg.node_ids[pairs["drug"].to_numpy()],
        "disease_id": kg.node_ids[pairs["disease"].to_numpy()],
        "label": pairs["label"].astype(np.int64),
        "weight": pairs["weight"].astype(np.float32),
        "source": pairs["source"],
        "split": pairs["split"],
    })


# ----------------------------------------------------------------------------- using a split
@dataclass(frozen=True)
class Pairs:
    """Drug-regimen / disease examples as tensors."""

    drug_idx: torch.Tensor      # long (n, max_regimen_size)
    pad_mask: torch.Tensor      # bool (n, max_regimen_size), True = padding
    disease_idx: torch.Tensor   # long (n,)
    labels: torch.Tensor        # float (n,)
    weight: torch.Tensor        # float (n,), how much each example counts in the loss

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def inputs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.drug_idx, self.pad_mask, self.disease_idx

    def take(self, rows: torch.Tensor) -> "Pairs":
        return Pairs(*(t[rows.to(t.device)] for t in
                       (self.drug_idx, self.pad_mask, self.disease_idx, self.labels, self.weight)))

    def to(self, device) -> "Pairs":
        return replace(self, **{k: getattr(self, k).to(device) for k in
                                ("drug_idx", "pad_mask", "disease_idx", "labels", "weight")})


class SplitData:
    """Everything training and testing need for one split. Pair tensors stay on the CPU."""

    def __init__(self, kg: KnowledgeGraph, table: pd.DataFrame):
        self.kg = kg
        self.table = table.reset_index(drop=True)
        self.num_nodes = kg.num_nodes
        self.num_drugs = kg.count("drug")             # drugs are global ids 0..num_drugs-1
        self.node_type = kg.node_type
        self._drug = torch.from_numpy(kg.global_ids(self.table["drug_id"], "drug"))
        self._disease = torch.from_numpy(kg.global_ids(self.table["disease_id"], "disease"))
        self._label = torch.from_numpy(np.array(self.table["label"], dtype=np.float32))
        self._weight = torch.from_numpy(np.array(self.table["weight"], dtype=np.float32))
        self._split = self.table["split"].to_numpy(dtype=object)
        self._source = self.table["source"].to_numpy(dtype=object)

        train = torch.from_numpy(self._split == "train")
        self._pair_edges = {}
        for relation, source, sign in ((TREATS, "treats", 1.0), (FAILED, "failed", -1.0)):
            rows = train & torch.from_numpy(self._source == source)
            self._pair_edges[relation] = (self._drug[rows], self._disease[rows], sign * self._weight[rows])
        edges = {r: self._pair_edges.get(r, kg.edges[r]) for r in RELATIONS}
        self._graph = RelationalGraph(kg.num_nodes, edges, symmetric=SYMMETRIC_RELATIONS)

        # nodes with an edge that is never hidden (any relation other than the drug-disease pairs)
        self._seen_without_pairs = torch.zeros(kg.num_nodes, dtype=torch.bool)
        for relation, (src, dst, _) in edges.items():
            if relation not in PAIR_RELATIONS:
                self._seen_without_pairs[src] = True
                self._seen_without_pairs[dst] = True

        positive_train = train & (self._label == 1)
        self._train_positive_keys = self._drug[positive_train] * self.num_nodes + self._disease[positive_train]
        self._drug_pool = torch.unique(torch.cat([e[0] for e in self._pair_edges.values()]))

    def to(self, device) -> "SplitData":
        """Keeps the graph on `device`, so per-step graphs need no further copying."""
        self._graph = self._graph.to(device)
        return self

    def model_config(self, **hyperparameters) -> ModelConfig:
        return ModelConfig(num_nodes=self.num_nodes, relations=self._graph.relation_names,
                           num_node_types=len(NODE_TYPES), **hyperparameters)

    def frame(self, split: str) -> pd.DataFrame:
        return self.table[self._split == split].reset_index(drop=True)

    def pairs(self, split: str) -> Pairs:
        rows = torch.from_numpy(np.flatnonzero(self._split == split))
        drug = self._drug[rows].unsqueeze(1)  # every regimen is currently one drug
        return Pairs(drug, torch.zeros_like(drug, dtype=torch.bool), self._disease[rows],
                     self._label[rows], self._weight[rows])

    def train_graph(self, asked: Optional[Pairs] = None) -> RelationalGraph:
        """
        The whole knowledge graph with all training pairs as edges, except the pairs in
        `asked`: a pair being asked about must not be visible.
        """
        graph = self._graph
        if asked is not None:
            for relation, edges in self._visible_pair_edges(asked).items():
                graph = graph.replace(relation, *edges)
        return graph

    def _visible_pair_edges(self, asked: Optional[Pairs]) -> dict:
        """The training pair edges, without the pairs in `asked`."""
        if asked is None:
            return self._pair_edges
        if asked.drug_idx.size(1) != 1:
            raise NotImplementedError("hiding asked edges is written for one-drug regimens")
        keys = (asked.drug_idx[:, 0] * self.num_nodes + asked.disease_idx).cpu()
        visible = {}
        for relation, (src, dst, weight) in self._pair_edges.items():
            keep = ~torch.isin(src * self.num_nodes + dst, keys)
            visible[relation] = (src[keep], dst[keep], weight[keep])
        return visible

    def eval_graph(self) -> RelationalGraph:
        """Graph for validation and testing: all training pairs visible, no held-out pair."""
        return self._graph

    def sample_negatives(self, disease_idx: torch.Tensor, per_disease: int, generator: torch.Generator,
                         all_drugs_share: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Random (drug, disease) pairs for the given diseases, skipping training positives.
        Each drug is drawn from all drugs with probability `all_drugs_share`, otherwise
        from the drugs that have a training pair. Both are needed: ranking scores every
        drug, so the model must also see drugs without a record as wrong answers.
        """
        disease = disease_idx.cpu().repeat_interleave(per_disease)
        drug = self._drug_pool[torch.randint(len(self._drug_pool), (len(disease),), generator=generator)]
        anywhere = torch.rand(len(disease), generator=generator) < all_drugs_share
        drug[anywhere] = torch.randint(self.num_drugs, (int(anywhere.sum()),), generator=generator)
        keep = ~torch.isin(drug * self.num_nodes + disease, self._train_positive_keys)
        return drug[keep], disease[keep]

    def seen_nodes(self, asked: Optional[Pairs] = None) -> torch.Tensor:
        """True for nodes with at least one edge in train_graph(asked)."""
        seen = self._seen_without_pairs.clone()
        for src, dst, _ in self._visible_pair_edges(asked).values():
            seen[src] = True
            seen[dst] = True
        return seen

    def ranking_pairs(self, split: str):
        """(held-out positives of the split, all known positives), each as (drug ids, disease ids)."""
        held = torch.from_numpy(self._split == split) & (self._label == 1)
        known = self._label == 1
        return ((self._drug[held].numpy(), self._disease[held].numpy()),
                (self._drug[known].numpy(), self._disease[known].numpy()))

    def popularity(self) -> torch.Tensor:
        """Reference ranking without a model: training approvals per drug, ties broken by edge count."""
        graph = self._graph
        degree = torch.zeros(self.num_drugs)
        for relation in (TREATS, FAILED, "drug_targets_gene"):
            src = graph.edges(relation)[0].cpu()
            degree += torch.bincount(src, minlength=self.num_drugs)[: self.num_drugs].float()
        approvals = torch.bincount(self._pair_edges[TREATS][0], minlength=self.num_drugs).float()
        return approvals * 1e5 + degree

    def fingerprint(self) -> str:
        """Changes if the graph or the split changes."""
        digest = hashlib.sha256(self.kg.fingerprint().encode())
        digest.update(pd.util.hash_pandas_object(self.table, index=False).to_numpy().tobytes())
        return digest.hexdigest()

    def summary(self) -> str:
        counts = self.table.groupby(["split", "source"]).size().unstack(fill_value=0)
        order = [s for s in (*SPLITS, "blocked") if s in counts.index]
        return "pairs per split:\n" + counts.loc[order].to_string()


def main():
    parser = argparse.ArgumentParser(description="Split a knowledge graph and report the result.")
    parser.add_argument("kg", nargs="?", default=str(DEFAULT_KG))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val_frac", type=float, default=SplitConfig.val_frac)
    parser.add_argument("--test_frac", type=float, default=SplitConfig.test_frac)
    parser.add_argument("--eval_negatives", type=int, default=SplitConfig.eval_negatives)
    parser.add_argument("--block_related", dest="block_related", action="store_true")
    parser.add_argument("--no_block_related", dest="block_related", action="store_false")
    parser.set_defaults(block_related=SplitConfig.block_related)
    args = parser.parse_args()
    kg = load_kg(args.kg)
    config = SplitConfig(args.seed, args.val_frac, args.test_frac, args.eval_negatives, args.block_related)
    print(SplitData(kg, make_split(kg, config)).summary())


if __name__ == "__main__":
    main()
