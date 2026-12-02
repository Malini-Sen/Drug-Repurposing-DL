"""
Tests the best model of each seed on that seed's held-out pairs, then averages.

The training scripts call this automatically.
    python scripts/test.py --run_dir runs/local                   # test every finished seed again
    python scripts/test.py --run_dir runs/hpc --summary_only      # average seeds trained in separate jobs

Written to each seed's folder: test_metrics.json, test_predictions.csv, top_drugs.csv
Written to the run folder:     summary.csv (mean and std over seeds)

Disease groups in the results (approved drugs are counted per disease):
    main        at least config.MIN_APPROVED_MAIN approved drugs, not vague: the headline result
    rare        fewer than that, not vague
    five_plus   at least 5, not vague
    vague       symptom terms, measurements and very broad terms
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from regimen import config as hp
from regimen.training.evaluate import evaluate_split, filtered_ranks, pair_metrics, ranking_metrics
from regimen.data.load_kg import load_kg
from regimen.models.model import ModelConfig, RegimenModel
from regimen.data.split import SplitData
from regimen.training.training import atomic_write

def test_seed(data: SplitData, seed_dir: Path, device, top_k: int = hp.TOP_DRUGS) -> dict:
    best = torch.load(seed_dir / "best.pt", map_location="cpu", weights_only=True)
    if best["fingerprint"] != data.fingerprint():
        raise SystemExit(f"{seed_dir / 'best.pt'} was trained on a different graph or split")
    model = RegimenModel(ModelConfig.from_dict(best["model_config"])).to(device)
    model.load_state_dict(best["model"])
    emb_index = best["emb_index"].to(device)
    out = evaluate_split(model, data, "test", emb_index, seed=best["seed"], top_k=top_k)

    frame = data.frame("test")
    pairs = data.pairs("test")
    labels = pairs.labels.numpy()
    unknown = (emb_index.cpu()[pairs.drug_idx] >= data.num_nodes).any(dim=1).numpy()  # drug has no edges
    scores = out["scores"]
    subsets = {"all": np.ones(len(frame), bool)}
    for source in ("failed", "random"):
        subsets[f"treats_vs_{source}"] = (labels == 1) | (frame["source"] == source).to_numpy()
    subsets["known_drug"], subsets["unknown_drug"] = ~unknown, unknown
    groups = data.disease_groups(pairs.disease_idx)
    subsets.update(groups)
    pair_results = {name: pair_metrics(labels[keep], scores[keep]) for name, keep in subsets.items() if keep.any()}
    popularity = data.popularity()
    popular = popularity[pairs.drug_idx[:, 0]].numpy()  # reference: the drug's popularity as the pair score
    for name in ("all", "main"):
        if subsets[name].any():
            pair_results[f"popularity_{name}"] = pair_metrics(labels[subsets[name]], popular[subsets[name]])

    held, known = data.ranking_pairs("test")
    held_unknown = (emb_index.cpu()[torch.from_numpy(held[0])] >= data.num_nodes).numpy()[out["rank_rows"]]
    reference, reference_rows, _ = filtered_ranks(lambda _disease: popularity, held, known)
    ranking_results = {
        "model": ranking_metrics(out["ranks"]),
        "model_known_drug": ranking_metrics(out["ranks"][~held_unknown]),
        "model_unknown_drug": ranking_metrics(out["ranks"][held_unknown]),
        "popularity_reference": ranking_metrics(reference),
    }
    for who, ranks, rows in (("model", out["ranks"], out["rank_rows"]), ("popularity", reference, reference_rows)):
        for name, keep in data.disease_groups(held[1][rows]).items():
            if keep.any():
                ranking_results[f"{who}_{name}"] = ranking_metrics(ranks[keep])
    result = {"seed": best["seed"], "best_epoch": best["epoch"], "pairs": pair_results, "ranking": ranking_results}

    predictions = frame.assign(score=scores, unknown_drug=unknown)
    atomic_write(seed_dir / "test_predictions.csv", lambda f: predictions.to_csv(f, index=False))
    record = {(r.drug_id, r.disease_id): f"{r.split} {r.source}" for r in data.table.itertuples()
              if r.source != "random"}
    names, ids = data.kg.node_names, data.kg.node_ids
    rows = []
    for disease, (drugs, logits) in out["top"].items():
        for rank, (drug, logit) in enumerate(zip(drugs.tolist(), logits.tolist()), start=1):
            rows.append({"disease_id": ids[disease], "disease": names[disease], "rank": rank,
                         "drug_id": ids[drug], "drug": names[drug], "score": float(1 / (1 + np.exp(-logit))),
                         "record": record.get((ids[drug], ids[disease]), "no record")})
    atomic_write(seed_dir / "top_drugs.csv", lambda f: pd.DataFrame(rows).to_csv(f, index=False))
    atomic_write(seed_dir / "test_metrics.json", lambda f: f.write_text(json.dumps(result, indent=2)))

    shown = "main" if "main" in pair_results else "all"
    overall = pair_results[shown]
    ranking = {"mrr": np.nan, "hits@100": np.nan, "median_rank": np.nan,
               **ranking_results.get(f"model_{shown}", ranking_results["model"])}
    print(f"seed {best['seed']} TEST, {shown} diseases (best epoch {best['epoch']}) | AUPRC {overall['auprc']:.4f} "
          f"AUROC {overall['auroc']:.4f} | MRR {ranking['mrr']:.4f} hits@100 {ranking['hits@100']:.3f} "
          f"median rank {ranking['median_rank']:.0f} of {data.num_drugs}", flush=True)
    return result


def summarise(run_dir: Path):
    files = sorted(run_dir.glob("seed_*/test_metrics.json"))
    if not files:
        print(f"no tested seeds in {run_dir}")
        return
    results = [json.loads(f.read_text()) for f in files]
    rows = [{"view": view, "subset": subset, **values}
            for r in results for view in ("pairs", "ranking") for subset, values in r[view].items()]
    summary = pd.DataFrame(rows).groupby(["view", "subset"]).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    atomic_write(run_dir / "summary.csv", lambda f: summary.to_csv(f))

    print(f"\ntest results, mean ± std over {len(results)} seed(s): {sorted(r['seed'] for r in results)}")
    for view, shown in (("pairs", ["auprc", "auroc", "p@50", "r@50"]),
                        ("ranking", ["mrr", "hits@10", "hits@100", "median_rank"])):
        part = summary.loc[view]
        table = pd.DataFrame({
            m: [f"{mean:.3f} ± {std:.3f}" if np.isfinite(std) else f"{mean:.3f}"
                for mean, std in zip(part[f"{m}_mean"], part[f"{m}_std"])]
            for m in shown if f"{m}_mean" in part
        }, index=part.index)
        print(f"\n{view}:\n{table.to_string()}")
    if len(results) < hp.MIN_SEEDS:
        print(f"\nWARNING: fewer than {hp.MIN_SEEDS} seeds; do not report these numbers as final.")


def load_seed_data(seed_dir: Path, kg=None, kg_path=None):
    """Rebuilds a seed's data from its saved split. Returns (data, kg)."""
    config = json.loads((seed_dir / "config.json").read_text())
    if kg is None:
        kg = load_kg(kg_path or hp.local_graph(config["kg"]))
    if kg.fingerprint() != config["kg_fingerprint"]:
        raise SystemExit(f"the knowledge graph differs from the one used for {seed_dir}")
    return SplitData(kg, pd.read_parquet(seed_dir / "split.parquet")), kg


def main():
    parser = argparse.ArgumentParser(description="Test the best model of every finished seed in a run.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--kg", default=None, help="if the knowledge graph has moved since training")
    parser.add_argument("--device", default=hp.DEVICE)
    parser.add_argument("--allow_unfinished", action="store_true", help="also test seeds still in training")
    parser.add_argument("--summary_only", action="store_true",
                        help="only average the test results already saved (quick, no GPU needed)")
    args = parser.parse_args()
    if args.summary_only:
        return summarise(Path(args.run_dir))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    run_dir, kg = Path(args.run_dir), None
    seed_dirs = sorted(run_dir.glob("seed_*"), key=lambda p: int(p.name.split("_")[1]))
    if not seed_dirs:
        raise SystemExit(f"no seed_* folders in {run_dir}")
    for seed_dir in seed_dirs:
        if not (seed_dir / "best.pt").exists():
            print(f"{seed_dir.name}: no best.pt yet, skipping")
            continue
        if (seed_dir / "last.pt").exists():
            last = torch.load(seed_dir / "last.pt", map_location="cpu", weights_only=True)
            if not last["state"]["finished"] and not args.allow_unfinished:
                print(f"{seed_dir.name}: training not finished, skipping")
                continue
        else:  # a shipped checkpoint: last.pt (the resume file) is not included
            print(f"{seed_dir.name}: no last.pt (shipped checkpoint), testing best.pt")
        data, kg = load_seed_data(seed_dir, kg, args.kg)
        test_seed(data.to(device), seed_dir, device)
    summarise(run_dir)


if __name__ == "__main__":
    main()
