"""
Connects the steps for each seed: load_kg -> split -> training -> test.
Used by scripts/train_local.py and scripts/train_hpc.py.

Run folder:
    seed_<s>/config.json, split.parquet   which graph and which held-out pairs
    seed_<s>/last.pt, best.pt, history.csv
    seed_<s>/test_metrics.json, test_predictions.csv, top_drugs.csv
    summary.csv

Running the same command again resumes: saved splits are reused.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd
import torch

from regimen import config as hp
from regimen.data.load_kg import DEFAULT_KG, load_kg
from regimen.data.split import TRIAL_MODES, SplitConfig, SplitData, make_split
from regimen.testing.run_test import summarise, test_seed
from regimen.training.training import StopRequest, TrainConfig, atomic_write, train_seed


def parse_args(argv=None, defaults=None):
    p = argparse.ArgumentParser(description="Split, train and test over several seeds.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--kg", default=str(DEFAULT_KG), help="knowledge graph folder or zip")
    p.add_argument("--run_dir", default="runs/default")
    p.add_argument("--seeds", type=int, nargs="+", default=list(hp.SEEDS))
    p.add_argument("--max_minutes", type=float, default=None, help="save and stop before this much time has passed")
    p.add_argument("--device", default=hp.DEVICE, help="auto, cpu or cuda")
    split = SplitConfig()
    p.add_argument("--val_frac", type=float, default=split.val_frac, help="share of drug-disease pairs")
    p.add_argument("--test_frac", type=float, default=split.test_frac, help="share of drug-disease pairs")
    p.add_argument("--eval_negatives", type=int, default=split.eval_negatives)
    p.add_argument("--block_related", dest="block_related", action="store_true",
                   help="remove training pairs on parent / child diseases of held-out pairs")
    p.add_argument("--no_block_related", dest="block_related", action="store_false", help="keep them")
    p.add_argument("--trial_pairs", choices=TRIAL_MODES, default=split.trial_pairs,
                   help="unapproved trial pairs: unused, graph edges only, or also weak positives")
    p.set_defaults(block_related=split.block_related)
    for f in fields(TrainConfig):  # the declared type, so e.g. LR = 1 in config.py still accepts 0.001 here
        if f.type == "bool":  # on/off: --name or --no_name
            p.add_argument(f"--{f.name}", dest=f.name, action="store_true")
            p.add_argument(f"--no_{f.name}", dest=f.name, action="store_false")
            p.set_defaults(**{f.name: f.default})
        else:
            p.add_argument(f"--{f.name}", type={"int": int, "float": float, "str": str}[f.type], default=f.default)
    p.set_defaults(**(defaults or {}))
    return p.parse_args(argv)


def prepare_split(kg, kg_path: str, config: SplitConfig, seed_dir: Path) -> pd.DataFrame:
    """Loads the seed's saved split, or makes and saves it."""
    config_file, split_file = seed_dir / "config.json", seed_dir / "split.parquet"
    if config_file.exists():
        saved = json.loads(config_file.read_text())
        if saved["split"] != asdict(config) or saved["kg_fingerprint"] != kg.fingerprint():
            raise SystemExit(f"{seed_dir} was made with other split settings or another graph. Use a new --run_dir.")
        return pd.read_parquet(split_file)
    seed_dir.mkdir(parents=True, exist_ok=True)
    table = make_split(kg, config)
    atomic_write(split_file, lambda f: table.to_parquet(f, index=False))
    record = {"kg": str(Path(kg_path).resolve()), "kg_fingerprint": kg.fingerprint(), "split": asdict(config)}
    atomic_write(config_file, lambda f: f.write_text(json.dumps(record, indent=2)))  # written last
    return pd.read_parquet(split_file)  # same column types on the first run and on resume


def main(argv=None, defaults=None):
    args = parse_args(argv, defaults)
    stop = StopRequest(args.max_minutes)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    budget = "none" if args.max_minutes is None else f"{args.max_minutes:.0f} min"
    print(f"torch {torch.__version__} | device: {name} | time budget: {budget}", flush=True)

    kg = load_kg(args.kg)
    print(kg.summary(), flush=True)
    train_config = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    run_dir = Path(args.run_dir)

    for seed in args.seeds:
        if stop.check():
            break
        seed_dir = run_dir / f"seed_{seed}"
        split_config = SplitConfig(seed, args.val_frac, args.test_frac, args.eval_negatives, args.block_related,
                                   args.trial_pairs)
        data = SplitData(kg, prepare_split(kg, args.kg, split_config, seed_dir)).to(device)
        print(f"\nseed {seed} {data.summary()}", flush=True)
        if not train_seed(data, train_config, seed, seed_dir, stop, device) or stop.check():
            break
        test_seed(data, seed_dir, device)
        if device.type == "cuda":
            print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)

    if stop.reason:
        print(f"\nstopped: {stop.reason}. Progress is saved in {run_dir}; run the same command again to resume.",
              flush=True)
        return
    summarise(run_dir)
