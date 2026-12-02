"""
Final test results for every trained model in one table. Guide: README_sweep.md

    python experiments/test_all.py                                  # everything under runs/sweep
    python experiments/test_all.py --runs runs/run3 runs/run4       # these run folders as well
    python experiments/test_all.py --summary_only                   # rebuild the table, no testing

IMPORTANT: choose your model on VALIDATION results, not on this table. Before testing, the
best validation trial is written to runs/test_all_choice.json and marked as the headline.
Picking another row because its test score is higher would overstate performance.

Only models tested on the same held-out pairs can be compared; they are shown in blocks.
Output: runs/test_all.csv, and test_metrics.json etc. in each seed folder.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install


import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

from regimen import config as hp  # plain Python; torch is imported later, after the GPU settings
import sweep

RUNS = hp.PROJECT_DIR / "runs"
CHOICE_FILE = RUNS / "test_all_choice.json"
OUTPUT = RUNS / "test_all.csv"
# column -> (view, subset, metric) in test_metrics.json
COLUMNS = {
    "auprc": ("pairs", "main", "auprc"),
    "auroc": ("pairs", "main", "auroc"),
    "top10": ("ranking", "model_main", "hits@10"),
    "top100": ("ranking", "model_main", "hits@100"),
    "mrr": ("ranking", "model_main", "mrr"),
    "median_rank": ("ranking", "model_main", "median_rank"),
    "all_auprc": ("pairs", "all", "auprc"),
    "all_p@50": ("pairs", "all", "p@50"),
    "failed_auroc": ("pairs", "treats_vs_failed", "auroc"),
    "pop_auprc": ("pairs", "popularity_main", "auprc"),
    "pop_top100": ("ranking", "popularity_main", "hits@100"),
    "pop_median_rank": ("ranking", "popularity_main", "median_rank"),
}


def model_name(folder: Path) -> str:
    try:
        return str(folder.resolve().relative_to(RUNS.resolve()))
    except ValueError:
        return str(folder)


def find_models(extra) -> list:
    """Run folders (they hold seed_* folders): everything under runs/sweep, plus `extra`."""
    found = {p.parent for p in sweep.SWEEP_DIR.glob("*/*/seed_*")}
    for path in map(Path, extra or []):
        if not list(path.glob("seed_*")):
            raise SystemExit(f"no seed_* folders in {path}")
        found.add(path)
    return sorted(found, key=model_name)


def seed_folders(model: Path) -> list:
    return sorted(model.glob("seed_*"), key=lambda p: int(p.name.split("_")[1]))


def unfinished_reason(seed_dir: Path):
    """None if the seed's training is complete."""
    if not (seed_dir / "best.pt").exists() or not (seed_dir / "config.json").exists():
        return "no trained model"
    record = seed_dir / "val.json"
    if record.exists():
        status = json.loads(record.read_text())["status"]
        return None if status == "ok" else status
    import torch
    last = seed_dir / "last.pt"
    if not last.exists() or not torch.load(last, map_location="cpu", weights_only=True)["state"]["finished"]:
        return "training not finished"
    return None


def best_on_validation():
    """The best unflagged trial; if every trial is flagged, the best one, with its flags."""
    choice = sweep.validation_choice()
    return choice if choice is not None else sweep.validation_choice(include_flagged=True)


def record_choice():
    """Writes down the validation winner before any testing; an existing record is kept."""
    if CHOICE_FILE.exists():
        chosen = json.loads(CHOICE_FILE.read_text())
        print(f"headline model (recorded earlier, on validation): {chosen['model']}")
        now = best_on_validation()
        if now is not None and "chosen_by" not in chosen and f"sweep/{now.group}/{now.trial}" != chosen["model"]:
            print(f"note: validation now favours sweep/{now.group}/{now.trial}. The earlier record is kept; delete "
                  f"{CHOICE_FILE.name} only if you have not used any test result to change your trials.")
        return chosen["model"]
    choice = best_on_validation()
    if choice is None:
        print("no sweep validation results: no model is marked as the headline")
        return None
    chosen = {"model": f"sweep/{choice.group}/{choice.trial}", "validation_combined": float(choice["combined"]),
              "warnings": choice.warnings, "seeds": choice.seeds, "settings": json.loads(choice.settings),
              "final_training_command": sweep.training_command(json.loads(choice.settings))}
    CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE_FILE.write_text(json.dumps(chosen, indent=2))
    print(f"headline model (best on validation, recorded in {CHOICE_FILE}): {chosen['model']}")
    if choice.warnings:
        print(f"WARNING: every trial is flagged; this one has: {choice.warnings}. Report these faults with it.")
    return chosen["model"]


def test_models(models, args):
    on_cluster = "SLURM_JOB_ID" in os.environ
    if args.device == "cpu":
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    elif not on_cluster:
        from regimen.training import gpu_local  # noqa: F401  (sets up the local AMD GPU)
    import torch

    from regimen.data.load_kg import load_kg
    from regimen.testing.run_test import load_seed_data, summarise, test_seed

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    graphs: dict = {}
    skipped = []
    for model in models:
        for seed_dir in seed_folders(model):
            reason = unfinished_reason(seed_dir)
            if reason:
                skipped.append(f"{model_name(seed_dir)}: {reason}")
                continue
            done, best = seed_dir / "test_metrics.json", seed_dir / "best.pt"
            if done.exists() and done.stat().st_mtime >= best.stat().st_mtime and not args.retest:
                continue
            path = Path(hp.local_graph(json.loads((seed_dir / "config.json").read_text())["kg"]))
            if path not in graphs:
                graphs[path] = load_kg(path)
            data, _ = load_seed_data(seed_dir, graphs[path])
            print(f"testing {model_name(seed_dir)}", flush=True)
            test_seed(data.to(device), seed_dir, device)
            del data
        if any((s / "test_metrics.json").exists() for s in seed_folders(model)):
            with contextlib.redirect_stdout(io.StringIO()):
                summarise(model)  # writes the model's own summary.csv
    if skipped:
        print("\nskipped (not finished):\n  " + "\n  ".join(skipped))


def pair_key(seed_dir: Path) -> str:
    """Identifies a seed's held-out test pairs, so that only like is compared with like."""
    split = pd.read_parquet(seed_dir / "split.parquet")
    test = split[split.split == "test"].sort_values(["drug_id", "disease_id"])
    return hashlib.sha256(pd.util.hash_pandas_object(test[["drug_id", "disease_id", "label"]],
                                                     index=False).to_numpy().tobytes()).hexdigest()


def collect(models, headline) -> pd.DataFrame:
    rows = []
    for model in models:
        seeds, values, keys, validation = [], [], [], []
        for seed_dir in seed_folders(model):
            file = seed_dir / "test_metrics.json"
            if not file.exists() or unfinished_reason(seed_dir):
                continue
            result = json.loads(file.read_text())
            seeds.append(result["seed"])
            values.append({c: result[v].get(s, {}).get(m, float("nan")) for c, (v, s, m) in COLUMNS.items()})
            keys.append(f"{result['seed']}:{pair_key(seed_dir)}")
            record = seed_dir / "val.json"
            if record.exists():
                validation.append(json.loads(record.read_text())["metrics"]["combined"])
        if not seeds:
            continue
        table = pd.DataFrame(values)
        name = model_name(model)
        row = {"model": name, "headline": name == headline, "seeds": " ".join(map(str, seeds)),
               "val_combined": sum(validation) / len(validation) if validation else float("nan"),
               "block": hashlib.sha256("|".join(keys).encode()).hexdigest()[:8]}
        for column in COLUMNS:
            row[column], row[f"{column}_std"] = table[column].mean(), table[column].std()
        rows.append(row)
    return pd.DataFrame(rows)


def show(table: pd.DataFrame):
    order = table.groupby("block").headline.any().sort_values(ascending=False).index
    for number, block in enumerate(order, start=1):
        part = table[table.block == block].sort_values("val_combined", ascending=False, na_position="last")
        shown = pd.DataFrame({"model": [("* " if h else "  ") + m for m, h in zip(part.model, part.headline)],
                              "val": part.val_combined.map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")})
        for column in ("auprc", "auroc", "top10", "top100", "mrr", "median_rank", "all_auprc", "all_p@50",
                       "failed_auroc"):
            form = "{:.0f}" if column == "median_rank" else "{:.3f}"
            shown[column] = [form.format(m) + (f" ±{s:.3f}" if column in ("auprc", "top100") and not pd.isna(s) else "")
                             for m, s in zip(part[column], part[f"{column}_std"])]
        popular = part.iloc[0]
        print(f"\n=== block {number}: same test pairs, seeds {popular.seeds}   (sorted by validation score)")
        print(shown.to_string(index=False))
        print(f"  popularity list on these pairs: auprc {popular.pop_auprc:.3f}, top100 {popular.pop_top100:.3f}, "
              f"median rank {popular.pop_median_rank:.0f}")
    print("\n* = chosen on validation before testing: report this one as your result. Other rows are for "
          "comparison.\nauprc to median_rank: main disease group. Rows in different blocks are not comparable.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Test every trained model and put the results in one table.")
    p.add_argument("--runs", nargs="+", help="more run folders, e.g. runs/run3 runs/run4")
    p.add_argument("--only", nargs="+", help="only models whose name contains one of these")
    p.add_argument("--summary_only", action="store_true", help="only rebuild the table from saved test results")
    p.add_argument("--retest", action="store_true", help="test again even if results exist")
    p.add_argument("--device", default=hp.DEVICE, help="auto, cpu or cuda")
    args = p.parse_args(argv)

    models = find_models(args.runs)
    if args.only:
        models = [m for m in models if any(word in model_name(m) for word in args.only)]
    if not models:
        raise SystemExit("no trained models found: run sweep.py first, or pass --runs")
    headline = record_choice()
    if not args.summary_only:
        test_models(models, args)
    table = collect(models, headline)
    if table.empty:
        print("no test results yet")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    show(table)
    print(f"\nsaved: {OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
