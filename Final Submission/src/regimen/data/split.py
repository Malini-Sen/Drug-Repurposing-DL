"""
Splits the drug-disease pairs of a loaded knowledge graph into train / val / test, and
builds what training and testing need from that split. No training here.

A pair is a treats edge (label 1) or a failed edge (label 0, weight |w|).
    val, test   held-out pairs: never edges in the graph
    blocked     training pairs removed because they would give away a held-out pair: the same
                drug on a parent or child disease, or a possible salt form of the drug on the
                same, parent or child disease
    train       everything else: edges in the graph, and training questions
Trial pairs (unapproved, in clinical trials) are never held out and are blocked by the same
rules. SplitConfig.trial_pairs sets their use: "off"; "graph" (split "graph": edges only);
"positive" (split "train": edges and weak positive examples).
Val and test also get random negatives (drug-disease pairs with no clinical record), because
there may be few failed pairs. Every other edge of the graph is used in full.

Check a split:  python -m regimen.data.split Dataset_v3_pheno --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch

from regimen import config as hp
from regimen.data.load_kg import (DEFAULT_KG, FAILED, NODE_TYPES, SYMMETRIC_RELATIONS, TREATS, TRIALS, KnowledgeGraph,
                     load_kg)
from regimen.models.model import ModelConfig, RelationalGraph

SPLITS = ("train", "graph", "val", "test")
EDGE_SPLITS = ("train", "graph")   # rows that are edges in the graph
TRIAL_MODES = ("off", "graph", "positive")


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 0
    val_frac: float = hp.VAL_FRAC
    test_frac: float = hp.TEST_FRAC
    eval_negatives: int = hp.EVAL_NEGATIVES    # random negatives per held-out positive, for val and test
    block_related: bool = hp.BLOCK_RELATED     # remove training pairs on parent / child diseases of held-out pairs
    trial_pairs: str = hp.TRIAL_PAIRS          # "off", "graph" or "positive"; see config.py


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
    if config.trial_pairs not in TRIAL_MODES:
        raise ValueError(f"trial_pairs must be one of {TRIAL_MODES}, not {config.trial_pairs!r}")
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

    pairs["split"] = split
    pairs["source"] = np.where(pairs["label"] == 1, "treats", "failed")
    if config.trial_pairs != "off" and TRIALS in kg.edges:
        src, dst, w = (t.numpy() for t in kg.edges[TRIALS])
        use = "train" if config.trial_pairs == "positive" else "graph"
        trials = pd.DataFrame({"drug": src, "disease": dst, "label": 1, "weight": w, "split": use,
                               "source": "trial"}).sort_values(["drug", "disease"], kind="stable")
        pairs = pd.concat([pairs, trials], ignore_index=True)
    _block(kg, pairs, config.block_related)

    # random negatives for val and test: drugs that have at least one drug-disease record,
    # so that "has any record" does not by itself separate them from positives
    n = kg.num_nodes
    recorded = pairs[pairs["source"] != "trial"]
    pool = np.unique(recorded["drug"].to_numpy())
    known = np.union1d(pairs["drug"].to_numpy() * n + pairs["disease"].to_numpy(),
                       (kg.clinical_pairs[0] * n + kg.clinical_pairs[1]).numpy())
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


def _block(kg: KnowledgeGraph, pairs: pd.DataFrame, block_related: bool):
    """Marks training pairs that would give away a held-out pair as "blocked" (in place)."""
    partners: dict = {}
    for a, b in kg.salt_pairs.t().tolist():
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    parents: dict = {}
    if block_related:
        child, parent, _ = (t.numpy() for t in kg.edges["disease_subclass_of"])
        for c, p in zip(child.tolist(), parent.tolist()):
            parents.setdefault(c, []).append(p)
    cache: dict = {}
    split = pairs["split"].to_numpy(dtype=object).copy()
    drugs, diseases = pairs["drug"].tolist(), pairs["disease"].tolist()
    held = np.isin(split, ("val", "test"))
    # the held-out pairs, also under every possible salt form of their drug
    held_pairs = {(form, c) for d, c, is_held in zip(drugs, diseases, held) if is_held
                  for form in {d} | partners.get(d, set())}
    above_held = {(d, a) for d, c in held_pairs for a in _ancestors(parents, c, cache)}
    for row in np.flatnonzero(np.isin(split, EDGE_SPLITS)):
        d, c = drugs[row], diseases[row]
        if ((d, c) in held_pairs or (d, c) in above_held
                or any((d, a) in held_pairs for a in _ancestors(parents, c, cache))):
            split[row] = "blocked"
    pairs["split"] = split


# ----------------------------------------------------------------------------- using a split
@dataclass(frozen=True)
class Pairs:
    """Drug-regimen / disease examples as tensors."""

    drug_idx: torch.Tensor      # long (n, max_regimen_size)
    pad_mask: torch.Tensor      # bool (n, max_regimen_size), True = padding
    disease_idx: torch.Tensor   # long (n,)
    labels: torch.Tensor        # float (n,)
    weight: torch.Tensor        # float (n,), how much each example counts in the loss
    trial: torch.Tensor         # bool (n,), a weak positive from clinical trials

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def inputs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.drug_idx, self.pad_mask, self.disease_idx

    def take(self, rows: torch.Tensor) -> "Pairs":
        return Pairs(**{f.name: getattr(self, f.name)[rows.to(self.labels.device)] for f in fields(self)})

    def to(self, device) -> "Pairs":
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class SplitData:
    """Everything training and testing need for one split. Pair tensors stay on the CPU."""

    def __init__(self, kg: KnowledgeGraph, table: pd.DataFrame):
        self.kg = kg
        self.table = table.reset_index(drop=True)
        self.num_nodes = kg.num_nodes
        self.num_drugs = kg.count("drug")             # drugs are global ids 0..num_drugs-1
        self.node_type = kg.node_type
        self.drug_features = kg.drug_features         # (num_drugs, f) or None
        self.has_structure = kg.has_structure         # bool per drug, or None
        self._drug = torch.from_numpy(kg.global_ids(self.table["drug_id"], "drug"))
        self._disease = torch.from_numpy(kg.global_ids(self.table["disease_id"], "disease"))
        self._label = torch.from_numpy(np.array(self.table["label"], dtype=np.float32))
        self._weight = torch.from_numpy(np.array(self.table["weight"], dtype=np.float32))
        self._split = self.table["split"].to_numpy(dtype=object)
        self._source = self.table["source"].to_numpy(dtype=object)

        visible = torch.from_numpy(np.isin(self._split, EDGE_SPLITS))
        self._pair_edges = {}
        relations = [(TREATS, "treats", 1.0), (FAILED, "failed", -1.0)]
        if (self._source == "trial").any():
            relations.append((TRIALS, "trial", 1.0))
        for relation, source, sign in relations:
            rows = visible & torch.from_numpy(self._source == source)
            self._pair_edges[relation] = (self._drug[rows], self._disease[rows], sign * self._weight[rows])
        # a split made without trial pairs leaves their relation out of the graph altogether
        edges = {r: self._pair_edges.get(r, e) for r, e in kg.edges.items()
                 if r != TRIALS or r in self._pair_edges}
        self._graph = RelationalGraph(kg.num_nodes, edges, symmetric=SYMMETRIC_RELATIONS)

        # nodes with an edge that is never hidden (any relation other than the drug-disease pairs)
        self._seen_without_pairs = torch.zeros(kg.num_nodes, dtype=torch.bool)
        for relation, (src, dst, _) in edges.items():
            if relation not in self._pair_edges:
                self._seen_without_pairs[src] = True
                self._seen_without_pairs[dst] = True

        # never sampled as a random negative: visible positives and anything with a clinical record
        positive_visible = visible & (self._label == 1)
        self._excluded_keys = torch.unique(torch.cat([
            self._drug[positive_visible] * self.num_nodes + self._disease[positive_visible],
            kg.clinical_pairs[0] * self.num_nodes + kg.clinical_pairs[1]]))
        self._drug_pool = torch.unique(torch.cat([self._pair_edges[r][0] for r in (TREATS, FAILED)]))

    def to(self, device) -> "SplitData":
        """Keeps the graph and drug features on `device`, so they need no further copying."""
        self._graph = self._graph.to(device)
        if self.drug_features is not None:
            self.drug_features = self.drug_features.to(device)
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
                     self._label[rows], self._weight[rows], torch.from_numpy(self._source[rows.numpy()] == "trial"))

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
        Random (drug, disease) pairs for the given diseases, skipping training positives
        and pairs with any clinical record.
        Each drug is drawn from all drugs with probability `all_drugs_share`, otherwise
        from the drugs that have a training pair. Both are needed: ranking scores every
        drug, so the model must also see drugs without a record as wrong answers.
        """
        disease = disease_idx.cpu().repeat_interleave(per_disease)
        drug = self._drug_pool[torch.randint(len(self._drug_pool), (len(disease),), generator=generator)]
        anywhere = torch.rand(len(disease), generator=generator) < all_drugs_share
        drug[anywhere] = torch.randint(self.num_drugs, (int(anywhere.sum()),), generator=generator)
        keep = ~torch.isin(drug * self.num_nodes + disease, self._excluded_keys)
        return drug[keep], disease[keep]

    # ------------------------------------------------------------------ candidates for the ranking loss
    def _candidate_tables(self):
        """Per disease: exclusion keys, the popular-drug list and the related-disease pool."""
        if hasattr(self, "_candidates"):
            return self._candidates
        n = self.num_nodes
        treats = torch.from_numpy(self._source == "treats")
        # never candidates: every recorded approval of the disease (any split) and every safety stop
        excluded = torch.unique(torch.cat([self._drug[treats] * n + self._disease[treats],
                                           self.kg.safety_pairs[0] * n + self.kg.safety_pairs[1]]))
        train = treats & torch.from_numpy(self._split == "train")  # only training approvals shape the pools
        count = torch.bincount(self._drug[train], minlength=self.num_drugs)
        order = torch.argsort(count, descending=True, stable=True)
        ranked_drugs = order[: int((count > 0).sum())].tolist()  # most training approvals first

        child, parent, _ = (t.tolist() for t in self.kg.edges["disease_subclass_of"])
        parents, children = {}, {}
        for c, p in zip(child, parent):
            parents.setdefault(c, set()).add(p)
            children.setdefault(p, set()).add(c)
        approved = {}
        for drug, disease in zip(self._drug[train].tolist(), self._disease[train].tolist()):
            approved.setdefault(disease, set()).add(drug)
        diseases = sorted(set(self._disease[train].tolist()))
        most_popular, pools = [], []
        excluded_set = set(excluded.tolist())
        for c in diseases:
            related = set(parents.get(c, ())) | set(children.get(c, ()))
            for p in parents.get(c, ()):
                related |= children.get(p, set())  # siblings
            related.discard(c)
            top = []
            for d in ranked_drugs:
                if d * n + c not in excluded_set:
                    top.append(d)
                    if len(top) == hp.RANK_POPULAR:
                        break
            most_popular.append(top)
            pool = set().union(*(approved.get(r, set()) for r in related)) if related else set()
            pools.append(sorted(d for d in pool if d * n + c not in excluded_set and d not in set(top)))

        def padded(lists, width):
            out = torch.full((len(lists), max(width, 1)), -1, dtype=torch.long)
            for i, values in enumerate(lists):
                out[i, : len(values)] = torch.tensor(values, dtype=torch.long)
            return out

        row_of = torch.full((n,), -1, dtype=torch.long)
        row_of[torch.tensor(diseases, dtype=torch.long)] = torch.arange(len(diseases))
        self._candidates = (excluded, row_of, padded(most_popular, hp.RANK_POPULAR),
                            padded(pools, max((len(p) for p in pools), default=1)))
        return self._candidates

    def rank_candidates(self, drug_idx: torch.Tensor, disease_idx: torch.Tensor,
                        generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        For approved training pairs: -> (drugs, valid), both (n, 1 + RANK_CANDIDATES). Column 0
        is the approved drug; the others are drugs it should outrank (see config.py). Invalid
        places (only when too few drugs qualify) must be ignored.
        """
        excluded, row_of, popular, pools = self._candidate_tables()
        drug_idx, disease_idx = drug_idx.cpu(), disease_idx.cpu()
        rows, n = row_of[disease_idx], len(drug_idx)
        if (rows < 0).any():
            raise ValueError("ranking candidates exist only for diseases with a training approval")
        total = hp.RANK_CANDIDATES
        related = pools[rows]  # random choice of up to RANK_RELATED of the pool, without repeats
        keys = torch.rand(related.shape, generator=generator).masked_fill(related < 0, -1.0)
        picked = keys.topk(min(hp.RANK_RELATED, related.size(1)), dim=1).indices
        related = related.gather(1, picked)
        anywhere = torch.randint(self.num_drugs, (n, 2 * total), generator=generator)  # spare ones to spare
        drugs = torch.cat([popular[rows], related, anywhere], dim=1)
        valid = (drugs >= 0) & ~torch.isin(drugs * self.num_nodes + disease_idx.unsqueeze(1), excluded)
        ordered, order = torch.sort(drugs, dim=1, stable=True)  # a repeated drug counts once
        repeat = torch.zeros_like(valid)
        repeat[:, 1:] = ordered[:, 1:] == ordered[:, :-1]
        valid &= ~torch.zeros_like(valid).scatter(1, order, repeat)
        # keep the first `total` valid ones, in the order popular, related, random
        first = torch.argsort((~valid).int(), dim=1, stable=True)[:, :total]
        drugs, valid = drugs.gather(1, first).clamp(min=0), valid.gather(1, first)
        return (torch.cat([drug_idx.unsqueeze(1), drugs], dim=1),
                torch.cat([torch.ones(n, 1, dtype=torch.bool), valid], dim=1))

    def seen_nodes(self, asked: Optional[Pairs] = None) -> torch.Tensor:
        """True for nodes with at least one edge in train_graph(asked)."""
        seen = self._seen_without_pairs.clone()
        for src, dst, _ in self._visible_pair_edges(asked).values():
            seen[src] = True
            seen[dst] = True
        return seen

    def ranking_pairs(self, split: str):
        """(held-out approvals of the split, all known approvals), each as (drug ids, disease ids)."""
        known = torch.from_numpy(self._source == "treats")
        held = torch.from_numpy(self._split == split) & known
        return ((self._drug[held].numpy(), self._disease[held].numpy()),
                (self._drug[known].numpy(), self._disease[known].numpy()))

    def disease_groups(self, disease_idx) -> dict:
        """
        Which scoring groups each disease belongs to -> {group: bool array}. Approved drugs
        are counted over the whole graph (all splits), because this describes the disease.
        """
        approved = torch.bincount(self._disease[torch.from_numpy(self._source == "treats")],
                                  minlength=self.num_nodes)
        disease_idx = torch.as_tensor(np.asarray(disease_idx), dtype=torch.long)
        count, vague = approved[disease_idx].numpy(), self.kg.vague[disease_idx].numpy()
        minimum = hp.MIN_APPROVED_MAIN
        return {"main": (count >= minimum) & ~vague, "rare": (count < minimum) & ~vague,
                "five_plus": (count >= 5) & ~vague, "vague": vague}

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
    parser.add_argument("--trial_pairs", choices=TRIAL_MODES, default=SplitConfig.trial_pairs)
    parser.set_defaults(block_related=SplitConfig.block_related)
    args = parser.parse_args()
    kg = load_kg(args.kg)
    config = SplitConfig(args.seed, args.val_frac, args.test_frac, args.eval_negatives, args.block_related,
                         args.trial_pairs)
    print(SplitData(kg, make_split(kg, config)).summary())


if __name__ == "__main__":
    main()
