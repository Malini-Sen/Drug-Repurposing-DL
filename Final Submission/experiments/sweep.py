"""
Compares setups and hyperparameters on VALIDATION data only. Test pairs are never scored here;
use test_all.py when the choice is made. Guide: README_sweep.md

    python experiments/sweep.py --stage setups --list        # what would run
    python experiments/sweep.py --stage setups               # 1. compare setups
    python experiments/sweep.py --stage hparams --base base  # 2. one hyperparameter at a time
    python experiments/sweep.py --stage combined --base base # 3. join the changes that helped
    python experiments/sweep.py --report                     # table of everything so far

Run the same command again to resume. Each run (one trial, one seed) writes only to its own
folder, runs/sweep/<group>/<trial>/seed_<s>/, so jobs can run side by side.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install


import argparse
import json
import os
import shlex
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from regimen import config as hp  # plain Python; torch is imported later, after the GPU settings

SWEEP_DIR = hp.PROJECT_DIR / "runs" / "sweep"

# =============================================================================== EDIT THE TRIALS HERE
# Settings every trial starts from. "kg" is a dataset folder, "trial_pairs" is off / graph / positive;
# any other key is a training setting from config.py in lower case (lr, dim, dropout, ...).
BASE = {"kg": "Dataset_v3_pheno", "trial_pairs": "graph", "drug_features": True}

# Stage 1: name -> what differs from BASE
SETUPS = {
    "base": {},
    "no_trials": {"trial_pairs": "off"},
    "trials_positive": {"trial_pairs": "positive"},       # as in run 3, to see whether the fault is gone
    "tissue": {"kg": "Dataset_v3_pheno_tissue"},
    "no_features": {"drug_features": False},
}

# Stage 2: one change at a time on top of the setup given with --base
HPARAMS = {
    "lr_0.001": {"lr": 0.001},
    "lr_0.01": {"lr": 0.01},
    "weight_decay_0.0001": {"weight_decay": 0.0001},
    "weight_decay_0.01": {"weight_decay": 0.01},
    "dropout_0.1": {"dropout": 0.1},
    "dropout_0.35": {"dropout": 0.35},
    "dim_32": {"dim": 32},
    "dim_128": {"dim": 128},
    "layers_1": {"gnn_layers": 1},
    "layers_3": {"gnn_layers": 3},
    "negatives_10": {"negatives_per_positive": 10},
    "all_drugs_0.25": {"negatives_all_drugs": 0.25},
    "all_drugs_0.75": {"negatives_all_drugs": 0.75},
    "steps_20": {"steps_per_epoch": 20},
    "id_dropout_0": {"drug_id_dropout": 0.0},
    "id_dropout_0.4": {"drug_id_dropout": 0.4},
}
NEEDS_MEMORY = ("dim_128", "layers_3")   # may not fit on an 8 GB GPU; run these on the HPC

SEEDS = [0, 1]

# ------------------------------------------------------------------------------- how results are judged
SCORE = "combined"            # average of main-group AUPRC and hits@100
NOISE = 0.01                  # score gaps below this are treated as noise
MIN_FAILED_AUROC = 0.55       # below this a trial cannot tell failed drugs from approved ones
MIN_ALL_P50 = 0.50            # below this most of its 50 most confident pairs (all diseases) are wrong
SHOWN = ("combined", "auprc", "hits@100", "mrr", "median_rank", "all_auprc", "all_p@50", "failed_auroc",
         "best_epoch", "stop_epoch", "minutes")
# ====================================================================================================


@dataclass(frozen=True)
class Job:
    group: str          # folder under runs/sweep: setups, hparams_<base> or combined_<base>
    trial: str
    seed: int
    settings: tuple     # sorted (name, value) pairs

    @property
    def folder(self) -> Path:
        return SWEEP_DIR / self.group / self.trial / f"seed_{self.seed}"


def _job(group, trial, seed, changes) -> Job:
    return Job(group, trial, seed, tuple(sorted({**BASE, **changes}.items())))


def stage_jobs(stage: str, base: str, seeds) -> list:
    if base not in SETUPS:
        raise SystemExit(f"--base must be one of {list(SETUPS)}")
    if stage == "setups":
        return [_job("setups", name, seed, changes) for name, changes in SETUPS.items() for seed in seeds]
    reference = [_job("setups", base, seed, SETUPS[base]) for seed in seeds]  # reused if already run
    if stage == "hparams":
        return reference + [_job(f"hparams_{base}", name, seed, {**SETUPS[base], **changes})
                            for name, changes in HPARAMS.items() for seed in seeds]
    changes = winning_changes(base)
    if len(changes) < 2:
        raise SystemExit(f"nothing to combine: {len(changes)} hyperparameter change(s) beat '{base}' by more "
                         f"than {NOISE} without a flag (see --report)")
    merged = dict(SETUPS[base])
    for name in changes:
        merged.update(HPARAMS[name])
    print(f"combining: {', '.join(changes)}")
    return reference + [_job(f"combined_{base}", "combined", seed, merged) for seed in seeds]


# ------------------------------------------------------------------------------- reading results
def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_results() -> pd.DataFrame:
    """One row per finished or failed run under runs/sweep."""
    rows = []
    for file in sorted(SWEEP_DIR.glob("*/*/seed_*/val.json")):
        record = _read_json(file)
        group, trial, seed = file.parts[-4], file.parts[-3], int(file.parts[-2].split("_")[1])
        rows.append({"group": group, "trial": trial, "seed": seed, "status": record["status"],
                     "settings": json.dumps(record["settings"], sort_keys=True), **record.get("metrics", {})})
    return pd.DataFrame(rows)


def flags_of(row) -> str:
    flags = []
    if row.get("failed_auroc", np.nan) < MIN_FAILED_AUROC:
        flags.append("failed-pairs")
    if row.get("all_p@50", np.nan) < MIN_ALL_P50:
        flags.append("top-50")
    return ",".join(flags)


def trial_table(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds per trial, with flags."""
    rows = []
    for (group, trial), part in results.groupby(["group", "trial"], sort=False):
        done = part[part["status"] == "ok"]
        row = {"group": group, "trial": trial, "seeds": sorted(done["seed"].tolist()),
               "problems": "; ".join(sorted(set(part.loc[part["status"] != "ok", "status"]))),
               "settings": part["settings"].iloc[0]}
        for name in SHOWN:
            values = done[name] if name in done else pd.Series(dtype=float)
            row[name], row[f"{name}_std"] = values.mean(), values.std()
        row["warnings"] = flags_of(row) if len(done) else ""   # not "flags": pandas uses that name
        rows.append(row)
    return pd.DataFrame(rows)


def gap_to(results: pd.DataFrame, group: str, trial: str, ref_group: str, ref_trial: str) -> float:
    """Score difference to a reference trial, over the seeds both have."""
    def scores(g, t):
        part = results[(results.group == g) & (results.trial == t) & (results.status == "ok")]
        return part.set_index("seed")[SCORE] if len(part) else pd.Series(dtype=float)
    a, b = scores(group, trial), scores(ref_group, ref_trial)
    shared = a.index.intersection(b.index)
    return float((a[shared] - b[shared]).mean()) if len(shared) else float("nan")


def winning_changes(base: str) -> list:
    """Hyperparameter trials that beat the base setup, at most one per setting."""
    results = load_results()
    if results.empty:
        return []
    table = trial_table(results)
    reference = table[(table.group == "setups") & (table.trial == base)]
    needed = len(reference.seeds.iloc[0]) if len(reference) else 0
    found = {}
    for _, row in table[table.group == f"hparams_{base}"].iterrows():
        if row.trial not in HPARAMS or row.warnings or len(row.seeds) < needed:  # every seed must have finished
            continue
        gap = gap_to(results, row.group, row.trial, "setups", base)
        key = tuple(sorted(HPARAMS[row.trial]))
        if gap > NOISE and gap > found.get(key, (0, ""))[0]:
            found[key] = (gap, row.trial)
    return [trial for _, trial in found.values()]


def validation_choice(table: pd.DataFrame = None, include_flagged: bool = False):
    """
    The trial with the best validation score among those with the most seeds, or None.
    Flagged trials are left out unless `include_flagged`.
    """
    if table is None:
        results = load_results()
        if results.empty:
            return None
        table = trial_table(results)
    usable = table[table[SCORE].notna()]
    if not include_flagged:
        usable = usable[usable.warnings == ""]
    if usable.empty:
        return None
    most = usable.seeds.map(len).max()
    usable = usable[usable.seeds.map(len) == most]
    return usable.loc[usable[SCORE].idxmax()]


def training_command(settings: dict) -> str:
    """The command that trains this setup on new splits, for the final test."""
    words = ["python scripts/train_local.py", f"--kg {shlex.quote(settings['kg'])}",
             f"--trial_pairs {settings['trial_pairs']}"]
    words.append("--drug_features" if settings.get("drug_features", True) else "--no_drug_features")
    words += [f"--{k} {v}" for k, v in sorted(settings.items()) if k not in ("kg", "trial_pairs", "drug_features")]
    return " ".join(words) + " --seeds 5 6 7 8 9 --run_dir runs/run4"


def report():
    results = load_results()
    if results.empty:
        print(f"no results yet in {SWEEP_DIR}")
        return
    table = trial_table(results)
    gaps = []
    for _, row in table.iterrows():
        base = row.group.split("_", 1)[1] if "_" in row.group else "base"
        gaps.append(gap_to(results, row.group, row.trial, "setups", base))
    table["gap_to_base"] = gaps
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(SWEEP_DIR / "report.csv", index=False)

    formats = {"median_rank": "{:.0f}", "best_epoch": "{:.0f}", "stop_epoch": "{:.0f}", "minutes": "{:.0f}"}
    for group, part in table.groupby("group", sort=False):
        shown = pd.DataFrame({"trial": part.trial, "seeds": part.seeds.map(len)})
        for name in SHOWN:
            form = formats.get(name, "{:.3f}")
            shown[name] = [("-" if pd.isna(m) else form.format(m)
                            + (f" ±{s:.3f}" if name == SCORE and not pd.isna(s) else ""))
                           for m, s in zip(part[name], part[f"{name}_std"])]
        shown["vs base"] = ["reference" if (group, trial) == ("setups", "base") else
                            "-" if pd.isna(g) else ("noise" if abs(g) < NOISE else f"{g:+.3f}")
                            for trial, g in zip(part.trial, part.gap_to_base)]
        shown["flags / problems"] = [" ".join(x for x in (f, p) if x) for f, p in zip(part.warnings, part.problems)]
        print(f"\n=== {group}   (validation only; sorted by {SCORE})")
        print(shown.loc[part[SCORE].sort_values(ascending=False).index].to_string(index=False))

    print(f"\nflags: failed-pairs = approved-against-failed AUROC under {MIN_FAILED_AUROC}; "
          f"top-50 = all-disease top-50 precision under {MIN_ALL_P50}")
    print(f"'noise' = within {NOISE} of the base setup. Full table: {SWEEP_DIR / 'report.csv'}")
    choice = validation_choice(table)
    if choice is None:
        print("\nno unflagged trial yet: nothing is suggested")
        return
    print(f"\nbest unflagged trial so far: {choice.group}/{choice.trial} ({SCORE} {choice[SCORE]:.3f}, "
          f"{len(choice.seeds)} seed(s)). Gaps under {NOISE} between top trials are not meaningful.")
    print("to train it on new splits for the final test:\n  " + training_command(json.loads(choice.settings)))


# ------------------------------------------------------------------------------- running
def run_job(job: Job, graphs: dict, stop, device, args) -> str:
    """Trains one trial on one seed and scores its best model on validation. -> status"""
    import torch

    from regimen.training.evaluate import evaluate_split, filtered_ranks, pair_metrics, ranking_metrics
    from regimen.data.load_kg import load_kg
    from regimen.models.model import ModelConfig, RegimenModel
    from regimen.training.pipeline import prepare_split
    from regimen.data.split import SplitConfig, SplitData
    from regimen.training.training import MAY_CHANGE_ON_RESUME, TrainConfig, atomic_write, train_seed

    settings = dict(job.settings)
    folder, record_file = job.folder, job.folder / "val.json"
    train_settings = {k: v for k, v in settings.items() if k not in ("kg", "trial_pairs")}
    unknown = set(train_settings) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise SystemExit(f"trial '{job.trial}' has unknown settings: {unknown}")
    config = TrainConfig(**train_settings)
    split = SplitConfig(seed=job.seed, trial_pairs=settings["trial_pairs"])
    # everything that defines this run, including config.py defaults, so old and new are never mixed
    stamp = {"settings": settings, "split": asdict(split),
             "config": {k: v for k, v in asdict(config).items() if k not in MAY_CHANGE_ON_RESUME}}
    previous = _read_json(folder / "sweep.json")
    if previous is not None and previous != stamp:
        changed = {f"{part}.{k}": (previous.get(part, {}).get(k), v) for part, values in stamp.items()
                   for k, v in values.items() if previous.get(part, {}).get(k) != v}
        raise SystemExit(f"{folder} was run with other settings (saved, now): {changed}\nRename the trial in "
                         "sweep.py, undo the config.py change, or delete that folder.")
    record = _read_json(record_file)
    if record and (record["status"] == "ok" or not args.retry_failed):
        return f"already {record['status']}"

    kg_path = Path(hp.local_graph(settings["kg"]))
    if str(kg_path) not in graphs:
        if not kg_path.exists():
            raise SystemExit(f"{kg_path} does not exist: build it with 'data_pipeline/build_kg.py'")
        graphs[str(kg_path)] = load_kg(kg_path)
    kg = graphs[str(kg_path)]
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(folder / "sweep.json", lambda f: f.write_text(json.dumps(stamp, indent=2)))

    def save(status, metrics=None):
        body = {"status": status, "settings": settings, "metrics": metrics or {}}
        atomic_write(record_file, lambda f: f.write_text(json.dumps(body, indent=2)))
        return status

    started = time.monotonic()
    data = model = None
    try:
        data = SplitData(kg, prepare_split(kg, str(kg_path), split, folder)).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if not train_seed(data, config, job.seed, folder, stop, device):
            return "interrupted"
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model = RegimenModel(ModelConfig.from_dict(best["model_config"])).to(device)
        model.load_state_dict(best["model"])
        out = evaluate_split(model, data, "val", best["emb_index"].to(device))  # all validation diseases

        frame, logits = data.frame("val"), out["logits"]
        known = (frame["source"] != "random").to_numpy()
        held, all_known = data.ranking_pairs("val")
        popularity = data.popularity()
        ranks, rows, _ = filtered_ranks(lambda _disease: popularity, held, all_known)
        popular = ranking_metrics(ranks[data.disease_groups(held[1][rows])["main"]])
        main_pairs = data.disease_groups(data.pairs("val").disease_idx)["main"]
        popular_score = popularity[data.pairs("val").drug_idx[:, 0]].numpy()
        labels = frame["label"].to_numpy()
        popular["auprc"] = pair_metrics(labels[main_pairs], popular_score[main_pairs])["auprc"]
        popular["failed_auroc"] = pair_metrics(labels[known], popular_score[known])["auroc"]
        history = pd.read_csv(folder / "history.csv")
        main, everything = out["metrics_main"], out["metrics"]
        metrics = {name: main[name] for name in ("combined", "auprc", "auroc", "mrr", "hits@10", "hits@100",
                                                 "median_rank")}
        metrics.update({
            "all_auprc": everything["auprc"], "all_p@50": everything.get("p@50", float("nan")),
            "failed_auroc": pair_metrics(frame["label"].to_numpy()[known], logits[known])["auroc"],
            **{f"popularity_{name}": popular.get(name, float("nan"))
               for name in ("auprc", "hits@10", "hits@100", "mrr", "median_rank", "failed_auroc")},
            "best_epoch": int(best["epoch"]), "stop_epoch": int(history["epoch"].max()),
            "minutes": float(history["seconds"].sum() / 60),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
        })
        return save("ok", metrics)
    except (RuntimeError, SystemExit) as error:
        if "out of memory" in str(error).lower():
            return save("out of memory")
        print(f"FAILED: {error}", flush=True)
        return save(f"failed: {str(error)[:200]}")
    finally:
        del data, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"({(time.monotonic() - started) / 60:.1f} min)", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare setups and hyperparameters on validation data.")
    p.add_argument("--stage", choices=("setups", "hparams", "combined"))
    p.add_argument("--base", default="base", help="setup the hyperparameter stages build on")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--only", nargs="+", help="run only these trial names")
    p.add_argument("--index", type=int, help="run only job number INDEX of --list (default in a Slurm array)")
    p.add_argument("--list", action="store_true", help="show the jobs and their state, run nothing")
    p.add_argument("--report", action="store_true", help="show the results so far, run nothing")
    p.add_argument("--retry_failed", action="store_true", help="run failed and out-of-memory jobs again")
    p.add_argument("--max_minutes", type=float, help="save and stop before this much time has passed")
    p.add_argument("--device", default=hp.DEVICE, help="auto, cpu or cuda")
    args = p.parse_args(argv)
    if args.report:
        return report()
    if not args.stage:
        raise SystemExit("choose --stage setups, hparams or combined (or --report)")

    jobs = stage_jobs(args.stage, args.base, args.seeds)
    if args.list:
        for i, job in enumerate(jobs):
            record = _read_json(job.folder / "val.json")
            state = record["status"] if record else ("started" if job.folder.exists() else "to do")
            changed = {k: v for k, v in job.settings if BASE.get(k) != v}
            note = "  (may need the HPC)" if job.trial in NEEDS_MEMORY else ""
            print(f"{i:>3}  {job.group}/{job.trial} seed {job.seed}  [{state}]  {changed or 'base'}{note}")
        print(f"{len(jobs)} jobs. Slurm: sbatch --array=0-{len(jobs) - 1} slurm/sweep.slurm sweep.py --stage "
              f"{args.stage} --base {args.base}")
        return
    index = args.index
    if index is None and os.environ.get("SLURM_ARRAY_TASK_ID") is not None:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if args.only:
        unknown = set(args.only) - {j.trial for j in jobs}
        if unknown:
            raise SystemExit(f"no such trial(s) in this stage: {unknown}")
        jobs = [j for j in jobs if j.trial in args.only]
    if index is not None:
        if not 0 <= index < len(jobs):
            print(f"job {index} does not exist ({len(jobs)} jobs): nothing to do")
            return
        jobs = [jobs[index]]

    # GPU settings come before torch is imported
    on_cluster = "SLURM_JOB_ID" in os.environ
    if args.device == "cpu":
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    elif not on_cluster:
        from regimen.training import gpu_local  # noqa: F401  (sets up the local AMD GPU)
    import torch

    from regimen.training.training import StopRequest

    if on_cluster and args.max_minutes is None:
        from regimen.training.gpu_hpc import time_budget_minutes
        args.max_minutes = time_budget_minutes()
    if args.device == "auto":
        if on_cluster and not torch.cuda.is_available():
            raise SystemExit("No GPU visible to torch. Check the --gres line and the torch install.")
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    stop = StopRequest(args.max_minutes)
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | "
          f"{len(jobs)} job(s) | time budget: {args.max_minutes or 'none'}", flush=True)

    graphs: dict = {}
    for number, job in enumerate(jobs, start=1):
        if stop.check():
            break
        print(f"\n##### [{number}/{len(jobs)}] {job.group}/{job.trial} seed {job.seed}", flush=True)
        print(f"{job.group}/{job.trial} seed {job.seed}: {run_job(job, graphs, stop, device, args)}", flush=True)
    if stop.reason:
        print(f"\nstopped: {stop.reason}. Run the same command again to resume.", flush=True)
        return
    if index is None:
        report()


if __name__ == "__main__":
    sys.exit(main())
