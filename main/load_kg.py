"""
Loads the complete knowledge graph. No splitting and no training here.

Input: kg_full.zip, or a folder, containing
    kg_full_nodes.parquet   node_id, node_type, name, idx
    kg_full_edges.parquet   src_id, src_type, relation, dst_id, dst_type, weight, src_idx, dst_idx
    meta.json               optional
kg_full_triples.tsv is not read: it repeats the edges.

Global node ids: all drugs, then all diseases, then all genes, each block ordered by `idx`.

Check a graph:  python load_kg.py kg_full.zip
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

import config as hp

DEFAULT_KG = hp.KG_PATH
NODE_TYPES = ("drug", "disease", "gene")  # order of the global id blocks

TREATS = "drug_treats_disease"
FAILED = "drug_failed_disease"
# relation -> (source type, destination type). The order fixes the model's weight matrices.
RELATIONS = {
    TREATS: ("drug", "disease"),
    FAILED: ("drug", "disease"),
    "drug_targets_gene": ("drug", "gene"),
    "disease_associated_gene": ("disease", "gene"),
    "disease_subclass_of": ("disease", "disease"),  # child -> parent
    "gene_interacts_gene": ("gene", "gene"),
}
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

    def __post_init__(self):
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
            for relation in RELATIONS:
                for tensor in self.edges[relation]:
                    digest.update(tensor.numpy().tobytes())
            self._fingerprint = digest.hexdigest()
        return self._fingerprint

    def summary(self) -> str:
        lines = ["nodes: " + ", ".join(f"{t} {self.count(t):,}" for t in NODE_TYPES)]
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
        lines += [f"note: {n}" for n in self.notes]
        if self.meta:
            lines.append(f"meta.json keys: {sorted(self.meta)}")
        return "\n".join(lines)


def _require(condition, message: str):
    if not condition:
        raise ValueError(message)


def _read_files(path: Path):
    """-> (nodes, edges, meta) from a zip file or a folder."""
    names = ("kg_full_nodes.parquet", "kg_full_edges.parquet", "meta.json")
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
    return nodes, edges, meta


def load_kg(path=DEFAULT_KG) -> KnowledgeGraph:
    nodes, edges, meta = _read_files(Path(path))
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
    skipped = edges["relation"].isin(SKIPPED_RELATIONS)
    for relation, count in edges.loc[skipped, "relation"].value_counts().items():
        notes.append(f"{relation}: {count:,} edges skipped")
    edges = edges[~skipped]
    unknown = set(edges["relation"]) - set(RELATIONS)
    _require(not unknown, f"unknown relations: {unknown}")
    tables = {}
    for relation, (src_type, dst_type) in RELATIONS.items():
        rows = edges[edges["relation"] == relation]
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

    tensors = {
        relation: (
            torch.from_numpy(np.array(t["src"], dtype=np.int64)),
            torch.from_numpy(np.array(t["dst"], dtype=np.int64)),
            torch.from_numpy(np.array(t["weight"], dtype=np.float32)),
        )
        for relation, t in tables.items()
    }
    return KnowledgeGraph(node_ids, nodes["name"].fillna(nodes["node_id"]).to_numpy(dtype=object),
                          torch.from_numpy(node_type), tensors, meta, notes)


def main():
    parser = argparse.ArgumentParser(description="Load a knowledge graph and report what is in it.")
    parser.add_argument("kg", nargs="?", default=str(DEFAULT_KG), help="kg_full.zip or a folder")
    print(load_kg(parser.parse_args().kg).summary())


if __name__ == "__main__":
    main()
