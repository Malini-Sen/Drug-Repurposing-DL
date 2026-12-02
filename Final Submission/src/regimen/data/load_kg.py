"""
Loads the complete knowledge graph. No splitting and no training here.

Input: a folder or zip containing
    kg_full_nodes.parquet   node_id, node_type, name, idx  [optional: smiles, drug_type, vague]
    kg_full_edges.parquet   src_id, src_type, relation, dst_id, dst_type, weight, src_idx, dst_idx
                            [trial edges also need: stage]
    meta.json               optional
    clinical_pairs.parquet  optional: drug_id, disease_id with any clinical record
    salt_candidates.parquet optional: drug_a, drug_b treated as possible forms of one drug
    drug_features.parquet   optional: node_id, bits (the "on" bits of a structure fingerprint)
Other files are not read. `data_pipeline/build_kg.py` writes this format.

Global node ids: all drugs, then diseases, genes, pathways and tissues, each block ordered by `idx`.

Check a graph:  python -m regimen.data.load_kg Dataset_v2
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from regimen import config as hp

DEFAULT_KG = hp.KG_PATH
NODE_TYPES = ("drug", "disease", "gene", "pathway", "tissue")  # order of the global id blocks

TREATS = "drug_treats_disease"
FAILED = "drug_failed_disease"
TRIALS = "drug_in_trials_disease"
# relation -> (source type, destination type). The order fixes the model's weight matrices.
RELATIONS = {
    TREATS: ("drug", "disease"),
    FAILED: ("drug", "disease"),
    "drug_targets_gene": ("drug", "gene"),
    "disease_associated_gene": ("disease", "gene"),
    "disease_subclass_of": ("disease", "disease"),  # child -> parent
    "gene_interacts_gene": ("gene", "gene"),
    TRIALS: ("drug", "disease"),
    "gene_in_pathway": ("gene", "pathway"),
    "disease_has_phenotype": ("disease", "disease"),  # phenotype terms are disease nodes
    "gene_expressed_in_tissue": ("gene", "tissue"),
}
# left out entirely when a graph has none
OPTIONAL_RELATIONS = (TRIALS, "gene_in_pathway", "disease_has_phenotype", "gene_expressed_in_tissue")
PAIR_RELATIONS = (TREATS, FAILED)          # what gets split into train / val / test
SYMMETRIC_RELATIONS = ("gene_interacts_gene",)
NEGATIVE_RELATIONS = (FAILED,)             # weights must be negative; all others non-negative
# Left out of the graph for now: not an efficacy label, and not used in training or testing.
SKIPPED_RELATIONS = ("drug_stopped_safety_disease",)

NODE_COLUMNS = ["node_id", "node_type", "name", "idx"]
EDGE_COLUMNS = ["src_id", "src_type", "relation", "dst_id", "dst_type", "weight", "src_idx", "dst_idx"]


@dataclass
class KnowledgeGraph:
    node_ids: np.ndarray        # position = global node id
    node_names: np.ndarray
    node_type: torch.Tensor     # long, index into NODE_TYPES
    edges: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # relation -> (src, dst, signed weight)
    meta: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    vague: torch.Tensor = None          # bool per node: disease too broad or vague to be scored
    smiles: np.ndarray = None           # per node, drug structure as text, or None
    drug_type: np.ndarray = None        # per node, e.g. "Small molecule", or None
    clinical_pairs: torch.Tensor = None  # long (2, n): drug, disease with any clinical record
    salt_pairs: torch.Tensor = None      # long (2, n): drugs that may be forms of one another
    drug_features: torch.Tensor = None   # float (num_drugs, f): fingerprint bits, then drug type; or None
    has_structure: torch.Tensor = None   # bool per drug: it has a structure fingerprint
    safety_pairs: torch.Tensor = None    # long (2, n): drug, disease stopped for safety (not in the graph)

    def __post_init__(self):
        if self.vague is None:
            self.vague = torch.zeros(len(self.node_ids), dtype=torch.bool)
        for name in ("clinical_pairs", "salt_pairs", "safety_pairs"):
            if getattr(self, name) is None:
                setattr(self, name, torch.zeros(2, 0, dtype=torch.long))
        self._index = pd.Index(self.node_ids)
        self._fingerprint = None

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    def count(self, node_type: str) -> int:
        return int((self.node_type == NODE_TYPES.index(node_type)).sum())

    def global_ids(self, node_ids, node_type: str) -> np.ndarray:
        """String ids -> global node ids; fails on unknown ids or the wrong node type."""
        node_ids = np.asarray(node_ids, dtype=object)
        found = self._index.get_indexer(node_ids)
        _require((found >= 0).all(), f"ids with no node: {list(node_ids[found < 0][:5])}")
        wrong = self.node_type.numpy()[found] != NODE_TYPES.index(node_type)
        _require(not wrong.any(), f"ids that are not {node_type} nodes: {list(node_ids[wrong][:5])}")
        return found.astype(np.int64)

    def fingerprint(self) -> str:
        """Changes if any node or edge changes."""
        if self._fingerprint is None:
            digest = hashlib.sha256("\n".join(self.node_ids).encode())
            for relation in self.edges:  # in the order of RELATIONS
                for tensor in self.edges[relation]:
                    digest.update(tensor.numpy().tobytes())
            for tensor in (self.clinical_pairs, self.salt_pairs):
                digest.update(tensor.numpy().tobytes())
            if self.drug_features is not None:
                digest.update(self.drug_features.numpy().tobytes())
            self._fingerprint = digest.hexdigest()
        return self._fingerprint

    def summary(self) -> str:
        lines = ["nodes: " + ", ".join(f"{t} {self.count(t):,}" for t in NODE_TYPES if self.count(t))]
        lines.append(f"{'relation':<26}{'edges':>12}{'min w':>8}{'max w':>8}")
        for relation, (_, _, weight) in self.edges.items():
            low, high = (f"{weight.min():.2f}", f"{weight.max():.2f}") if len(weight) else ("-", "-")
            lines.append(f"{relation:<26}{len(weight):>12,}{low:>8}{high:>8}")
        failed = self.edges[FAILED][2]
        if len(failed):
            values, counts = torch.unique((failed * 1000).round() / 1000, return_counts=True)
            if len(values) <= 10:
                lines.append("failed weights: " + ", ".join(
                    f"{v:g}: {c:,}" for v, c in zip(values.tolist(), counts.tolist())))
        if self.clinical_pairs.size(1):
            lines.append(f"clinical pairs (never random negatives): {self.clinical_pairs.size(1):,}")
        if self.salt_pairs.size(1):
            lines.append(f"possible salt-form drug pairs: {self.salt_pairs.size(1):,}")
        if self.drug_features is not None:
            lines.append(f"drug features: {self.drug_features.size(1)} per drug; "
                         f"{int(self.has_structure.sum()):,} drugs have a structure fingerprint")
        lines += [f"note: {n}" for n in self.notes]
        if self.meta:
            lines.append(f"meta.json keys: {sorted(self.meta)}")
        return "\n".join(lines)


def _require(condition, message: str):
    if not condition:
        raise ValueError(message)


def _read_files(path: Path):
    """-> (nodes, edges, meta, extra tables) from a zip file or a folder."""
    names = ("kg_full_nodes.parquet", "kg_full_edges.parquet", "meta.json",
             "clinical_pairs.parquet", "salt_candidates.parquet", "drug_features.parquet")
    _require(path.exists(), f"{path} does not exist")
    content = {}
    if path.is_dir():
        for name in names:
            if (path / name).exists():
                content[name] = (path / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:  # read in memory, nothing is extracted
            for name in names:
                matches = [m for m in archive.namelist()
                           if Path(m).name == name and not m.startswith("__MACOSX")]
                _require(len(matches) <= 1, f"{path} contains several files called {name}")
                if matches:
                    content[name] = archive.read(matches[0])
    for name in names[:2]:
        _require(name in content, f"{name} is missing from {path}")
    nodes = pd.read_parquet(io.BytesIO(content[names[0]]))
    edges = pd.read_parquet(io.BytesIO(content[names[1]]))
    meta = json.loads(content["meta.json"]) if "meta.json" in content else {}
    extra = {name.split(".")[0]: pd.read_parquet(io.BytesIO(content[name])) for name in names[3:] if name in content}
    return nodes, edges, meta, extra


def load_kg(path=DEFAULT_KG) -> KnowledgeGraph:
    nodes, edges, meta, extra = _read_files(Path(path))
    notes = [] if meta else ["no meta.json"]
    _require(set(NODE_COLUMNS) <= set(nodes.columns),
             f"nodes file is missing columns {set(NODE_COLUMNS) - set(nodes.columns)}")
    _require(set(EDGE_COLUMNS) <= set(edges.columns),
             f"edges file is missing columns {set(EDGE_COLUMNS) - set(edges.columns)}")

    # ---- nodes
    unknown = set(nodes["node_type"]) - set(NODE_TYPES)
    _require(not unknown, f"unknown node types: {unknown}")
    _require(nodes["node_id"].is_unique, "node_id is not unique")
    rank = nodes["node_type"].map({t: i for i, t in enumerate(NODE_TYPES)})
    nodes = nodes.assign(_rank=rank).sort_values(["_rank", "idx"], kind="stable").reset_index(drop=True)
    for node_type, group in nodes.groupby("node_type"):
        _require(np.array_equal(group["idx"].to_numpy(), np.arange(len(group))),
                 f"idx of {node_type} nodes is not 0..n-1")
    node_ids = nodes["node_id"].to_numpy(dtype=object)
    node_type = np.array(nodes["_rank"], dtype=np.int64)
    node_idx = np.array(nodes["idx"], dtype=np.int64)
    index = pd.Index(node_ids)

    # ---- edges
    safety = edges[edges["relation"] == "drug_stopped_safety_disease"]  # kept only to exclude candidates
    safety_ends = [index.get_indexer(safety[c]) for c in ("src_id", "dst_id")]
    known = (safety_ends[0] >= 0) & (safety_ends[1] >= 0)
    safety_pairs = torch.from_numpy(np.stack([e[known] for e in safety_ends]).astype(np.int64))
    skipped = edges["relation"].isin(SKIPPED_RELATIONS)
    for relation, count in edges.loc[skipped, "relation"].value_counts().items():
        notes.append(f"{relation}: {count:,} edges skipped")
    edges = edges[~skipped]
    unknown = set(edges["relation"]) - set(RELATIONS)
    _require(not unknown, f"unknown relations: {unknown}")
    tables = {}
    for relation, (src_type, dst_type) in RELATIONS.items():
        rows = edges[edges["relation"] == relation]
        if relation in OPTIONAL_RELATIONS and len(rows) == 0:
            continue
        if relation == TRIALS:  # weights come from config.TRIAL_WEIGHTS, by trial stage
            _require("stage" in rows.columns, f"{TRIALS} edges need a stage column")
            weights = rows["stage"].map(hp.TRIAL_WEIGHTS)
            if weights.isna().any():
                notes.append(f"{TRIALS}: {int(weights.isna().sum()):,} edges with a stage not in TRIAL_WEIGHTS unused")
            rows = rows.assign(weight=weights)[weights.notna()]
            if len(rows) == 0:
                continue
        ends = {}
        for side, expected in (("src", src_type), ("dst", dst_type)):
            found = index.get_indexer(rows[f"{side}_id"])
            _require((found >= 0).all(),
                     f"{relation}: {side}_id with no node: {list(rows[f'{side}_id'][found < 0][:5])}")
            right = (node_type[found] == NODE_TYPES.index(expected)) & (rows[f"{side}_type"] == expected).to_numpy()
            _require(right.all(), f"{relation}: every {side} must be a {expected}")
            _require(np.array_equal(node_idx[found], rows[f"{side}_idx"].to_numpy()),
                     f"{relation}: {side}_idx does not match the nodes file")
            ends[side] = found
        weight = np.array(rows["weight"], dtype=np.float64)
        _require(np.isfinite(weight).all(), f"{relation}: missing or non-finite weight")
        if relation in NEGATIVE_RELATIONS:
            _require((weight < 0).all(), f"{relation}: weights must be negative")
        else:
            _require((weight >= 0).all(), f"{relation}: weights must not be negative")
        table = pd.DataFrame({"src": ends["src"], "dst": ends["dst"], "weight": weight})
        # repeated edges: keep the strongest
        table = (table.assign(_strength=np.abs(weight))
                 .sort_values(["src", "dst", "_strength"], ascending=[True, True, False], kind="stable")
                 .drop_duplicates(["src", "dst"]).drop(columns="_strength"))
        if len(table) < len(rows):
            notes.append(f"{relation}: {len(rows) - len(table):,} repeated edges merged (strongest weight kept)")
        if len(table) == 0:
            notes.append(f"{relation}: no edges")
        tables[relation] = table

    _require(len(tables[TREATS]) > 0, f"no {TREATS} edges: there is nothing to predict")
    n = len(node_ids)
    treats_keys = (tables[TREATS]["src"] * n + tables[TREATS]["dst"]).to_numpy()
    clash = np.isin((tables[FAILED]["src"] * n + tables[FAILED]["dst"]).to_numpy(), treats_keys)
    if clash.any():
        notes.append(f"{int(clash.sum()):,} pairs are both treats and failed: kept as treats")
        tables[FAILED] = tables[FAILED][~clash]
    if TRIALS in tables:  # a recorded approval or failure outranks "in trials"
        failed_keys = (tables[FAILED]["src"] * n + tables[FAILED]["dst"]).to_numpy()
        keys = (tables[TRIALS]["src"] * n + tables[TRIALS]["dst"]).to_numpy()
        clash = np.isin(keys, np.concatenate([treats_keys, failed_keys]))
        if clash.any():
            notes.append(f"{int(clash.sum()):,} trial pairs are also treats or failed: not used as trial pairs")
            tables[TRIALS] = tables[TRIALS][~clash]

    tensors = {
        relation: (
            torch.from_numpy(np.array(t["src"], dtype=np.int64)),
            torch.from_numpy(np.array(t["dst"], dtype=np.int64)),
            torch.from_numpy(np.array(t["weight"], dtype=np.float32)),
        )
        for relation, t in tables.items()
    }
    def id_pairs(name, columns, types):
        """Optional table of node-id pairs -> long (2, n); rows naming unknown nodes are dropped."""
        if name not in extra:
            return None
        table = extra[name]
        _require(set(columns) <= set(table.columns), f"{name} needs the columns {columns}")
        ends = [index.get_indexer(table[c]) for c in columns]
        keep = np.ones(len(table), dtype=bool)
        for found, expected in zip(ends, types):
            keep &= (found >= 0) & (node_type[found] == NODE_TYPES.index(expected))
        if not keep.all():
            notes.append(f"{name}: {int((~keep).sum()):,} rows without matching nodes ignored")
        return torch.from_numpy(np.stack([found[keep] for found in ends]).astype(np.int64))

    def column(name):
        return nodes[name].to_numpy(dtype=object) if name in nodes.columns else None

    features = has_structure = None
    if "drug_features" in extra:
        num_drugs = int((node_type == NODE_TYPES.index("drug")).sum())  # drugs are ids 0..num_drugs-1
        table = extra["drug_features"]
        _require({"node_id", "bits"} <= set(table.columns), "drug_features needs the columns node_id and bits")
        found = index.get_indexer(table["node_id"])
        keep = (found >= 0) & (found < num_drugs)
        _require(keep.all(), "drug_features names a node that is not a drug")
        bits = [np.asarray(b, dtype=np.int64) for b in table["bits"]]
        size = hp.FINGERPRINT_BITS
        rows = np.repeat(found, [len(b) for b in bits])
        columns = np.concatenate(bits) if bits else np.zeros(0, dtype=np.int64)
        _require(len(columns) == 0 or (columns.min() >= 0 and columns.max() < size),
                 f"fingerprint bits must be below FINGERPRINT_BITS ({size})")
        matrix = np.zeros((num_drugs, size), dtype=np.float32)
        matrix[rows, columns] = 1.0
        parts = [torch.from_numpy(matrix)]
        if "drug_type" in nodes.columns:  # one column per type, in alphabetical order
            kinds = nodes["drug_type"].iloc[:num_drugs].fillna("Unknown")
            one_hot = pd.get_dummies(kinds).sort_index(axis=1).to_numpy(dtype=np.float32)
            parts.append(torch.from_numpy(one_hot.copy()))
        features = torch.cat(parts, dim=1)
        has_structure = torch.zeros(num_drugs, dtype=torch.bool)
        has_structure[torch.from_numpy(found.astype(np.int64))] = True

    vague = None
    if "vague" in nodes.columns:
        vague = torch.from_numpy(nodes["vague"].fillna(False).to_numpy(dtype=bool).copy())
    graph = KnowledgeGraph(node_ids, nodes["name"].fillna(nodes["node_id"]).to_numpy(dtype=object),
                          torch.from_numpy(node_type), tensors, meta, notes, vague,
                          column("smiles"), column("drug_type"),
                          id_pairs("clinical_pairs", ["drug_id", "disease_id"], ["drug", "disease"]),
                          id_pairs("salt_candidates", ["drug_a", "drug_b"], ["drug", "drug"]),
                          features, has_structure)
    graph.safety_pairs = safety_pairs  # not part of the fingerprint, so earlier checkpoints still match
    return graph


def main():
    parser = argparse.ArgumentParser(description="Load a knowledge graph and report what is in it.")
    parser.add_argument("kg", nargs="?", default=str(DEFAULT_KG), help="kg_full.zip or a folder")
    print(load_kg(parser.parse_args().kg).summary())


if __name__ == "__main__":
    main()
