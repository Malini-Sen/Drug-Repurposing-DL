"""
Makes a copy of a graph folder without some relations. Nodes, pairs and features are kept, so
the drug-disease splits are the same as on the source graph.

    python data_pipeline/derive_kg.py Dataset_v3_pheno Dataset_v3_pheno_no_ppi --drop gene_interacts_gene
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[3]


def derive(source: Path, target: Path, drop) -> bool:
    """Returns False if `target` already exists. Written under a temporary name, then renamed."""
    if target.exists():
        return False
    edges = pq.read_table(source / "kg_full_edges.parquet")
    present = set(edges.column("relation").unique().to_pylist())
    missing = set(drop) - present
    if missing:
        raise SystemExit(f"{source} has no relation(s) {missing}")
    keep = edges.filter(pc.invert(pc.is_in(edges.column("relation"), value_set=pa.array(list(drop)))))
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    shutil.copytree(source, temporary, ignore=shutil.ignore_patterns("kg_full_edges.parquet"))
    pq.write_table(keep, temporary / "kg_full_edges.parquet")
    meta_file = temporary / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    meta["derived_from"] = source.name
    meta["relations_dropped"] = {r: int(pc.sum(pc.equal(edges.column("relation"), r)).as_py()) for r in drop}
    meta_file.write_text(json.dumps(meta, indent=2))
    try:
        os.rename(temporary, target)
    except OSError:  # another job made it first
        shutil.rmtree(temporary)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Copy a graph without some relations.")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--drop", nargs="+", required=True)
    args = parser.parse_args()
    made = derive(PROJECT / args.source, PROJECT / args.target, args.drop)
    print(f"{args.target}: {'written' if made else 'already exists'}")


if __name__ == "__main__":
    main()
