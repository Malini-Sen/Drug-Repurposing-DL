"""
The follow-up experiments: one change each from the chosen settings, judged on VALIDATION
data over 5 seeds against a control run on the same hardware. Guide: README.md

    python experiments/followup.py list                      # every job, its number and state
    python experiments/followup.py run --index 7             # one job (the Slurm scripts do this)
    python experiments/followup.py run --arms control no_ppi # some arms, one after another
    python experiments/followup.py trial --index 0           # 2 epochs: does it fit, how fast
    python experiments/followup.py report                    # paired comparison and verdicts
    python experiments/followup.py final failed_x10 --seed 5 # train a chosen arm on new splits, and test

Results: runs/arms/<arm>/seed_<s>/. Nothing outside this folder is read or written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install


import argparse
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from regimen import config as hp  # plain Python; torch is imported later, after the GPU settings
import sweep
from regimen.data.derive import derive

# =============================================================================== EDIT THE ARMS HERE
# The chosen settings of the reported model (runs/final_auto), pinned so config.py changes
# cannot move the control.
BASE = {"kg": "Dataset_v3_pheno", "trial_pairs": "off", "drug_features": True, "dropout": 0.1,
        "negatives_all_drugs": 0.25}
ARMS = {
    "control": {},
    "no_features": {"drug_features": False},
    "tissue": {"kg": "Dataset_v3_pheno_tissue"},
    "no_ppi": {"kg": "Dataset_v3_pheno_no_ppi"},
    "no_phenotype": {"kg": "Dataset_v3_pheno_no_phenotype"},
    "failed_x10": {"failed_loss_multiplier": 10.0},
    "mean_pool": {"bypass_single": True},
    "mixed_loss": {"rank_loss_share": 0.5},
    "dim_96": {"dim": 96},
    "dim_128": {"dim": 128},
    "dim_192": {"dim": 192},
    "layers_1": {"gnn_layers": 1},
    "layers_3": {"gnn_layers": 3},
    "layers_4": {"gnn_layers": 4},
}
LARGE = ("dim_192", "layers_4")   # submitted to the 48 GB GPU
DERIVED = {  # graph -> (source graph, relations left out); made when first needed
    "Dataset_v3_pheno_no_ppi": ("Dataset_v3_pheno", ["gene_interacts_gene"]),
    "Dataset_v3_pheno_no_phenotype": ("Dataset_v3_pheno", ["disease_has_phenotype"]),
}
SEEDS = [0, 1, 2, 3, 4]
FINAL_SEEDS = [5, 6, 7, 8, 9]
# ------------------------------------------------------------------------------- acceptance rule
MIN_BETTER_SEEDS = 4              # combined must improve in at least this many of the seeds ...
STANDARD_ERRORS = 2.0             # ... and the mean paired gain must exceed this many standard errors
# ====================================================================================================

RUNS = hp.PROJECT_DIR / "runs"
TRIALS = RUNS / "trial"
GROUP = "arms"
sweep.SWEEP_DIR = RUNS            # jobs live in runs/<group>/<arm>/seed_<s>
METRICS = ("combined", "auprc", "hits@10", "hits@100", "mrr", "median_rank", "failed_auroc")


def jobs(group: str = GROUP) -> list:
    """All jobs in a fixed order: the job number is the position in this list."""
    return [sweep.Job(group, arm, seed, tuple(sorted({**BASE, **ARMS[arm]}.items())))
            for arm in ARMS for seed in SEEDS]


def state(job) -> str:
    record = job.folder / "val.json"
    if record.exists():
        return json.loads(record.read_text())["status"]
    return "started" if job.folder.exists() else "to do"


def ensure_graph(name: str):
    if name in DERIVED:
        source, drop = DERIVED[name]
        if derive(hp.DATA_DIR / source, hp.DATA_DIR / name, drop):
            print(f"made {name} from {source} without {drop}", flush=True)
    if not (hp.DATA_DIR / name).exists():
        raise SystemExit(f"{hp.DATA_DIR / name} is missing")


# ------------------------------------------------------------------------------- running
def start_torch(args):
    """GPU settings must come before torch is imported. -> (torch, device, stop request)"""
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
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"torch {torch.__version__} | {name} | time budget: {args.max_minutes or 'none'}", flush=True)
    return torch, device, StopRequest(args.max_minutes)


def selected(args) -> list:
    every = jobs()
    index = args.index
    if index is None and not args.arms and os.environ.get("SLURM_ARRAY_TASK_ID") is not None:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if index is not None:
        if not 0 <= index < len(every):
            raise SystemExit(f"job {index} does not exist: there are {len(every)}")
        return [every[index]]
    if not args.arms:
        raise SystemExit("say which jobs: --index N, or --arms NAME [NAME ...]")
    unknown = set(args.arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; the arms are {list(ARMS)}")
    return [j for j in every if j.trial in args.arms and j.seed in (args.seeds or SEEDS)]


def run(args):
    chosen = selected(args)
    for job in chosen:
        ensure_graph(dict(job.settings)["kg"])
    _, device, stop = start_torch(args)
    graphs: dict = {}
    failed = False
    for job in chosen:
        if stop.check():
            break
        print(f"\n##### {job.trial} seed {job.seed}", flush=True)
        outcome = sweep.run_job(job, graphs, stop, device, SimpleNamespace(retry_failed=args.retry_failed))
        print(f"{job.trial} seed {job.seed}: {outcome}", flush=True)
        failed |= outcome.startswith(("failed", "out of memory"))
    if stop.reason:
        print(f"stopped: {stop.reason}. Submit or run the same job again to resume.", flush=True)
    return 1 if failed else 0


def trial(args):
    """Two epochs of one arm: memory and speed, before spending hours. Results in runs/trial/."""
    job = selected(args)[0]
    settings = {**dict(job.settings), "epochs": 2, "val_every": 1, "min_epochs": 1}
    ensure_graph(settings["kg"])
    _, device, stop = start_torch(args)
    test_job = sweep.Job("trial", job.trial, job.seed, tuple(sorted(settings.items())))
    outcome = sweep.run_job(test_job, {}, stop, device, SimpleNamespace(retry_failed=True))
    print(f"trial {job.trial}: {outcome}")
    return 0 if outcome in ("ok", "already ok") else 1


def trials_table():
    rows = []
    for arm in ARMS:
        for record in sorted((TRIALS / arm).glob("seed_*/val.json")):
            body = json.loads(record.read_text())
            history = record.parent / "history.csv"
            seconds = pd.read_csv(history)["seconds"].iloc[-1] if history.exists() else float("nan")
            rows.append({"arm": arm, "status": body["status"],
                         "peak_gpu_gb": body["metrics"].get("peak_gpu_gb", float("nan")),
                         "seconds_per_epoch": seconds})
    if not rows:
        print("no trial runs yet")
        return 0
    table = pd.DataFrame(rows)
    table["hours_for_300_epochs"] = table.seconds_per_epoch * 300 / 3600
    print(table.round(2).to_string(index=False))
    return 0


# ------------------------------------------------------------------------------- report
def load_results() -> pd.DataFrame:
    rows = []
    for job in jobs():
        record = job.folder / "val.json"
        if not record.exists():
            continue
        body = json.loads(record.read_text())
        rows.append({"arm": job.trial, "seed": job.seed, "status": body["status"], **body["metrics"]})
    return pd.DataFrame(rows)


def paired(arm: pd.DataFrame, control: pd.DataFrame, metric: str):
    """Mean difference arm - control over shared seeds, its standard error, and the differences."""
    difference = (arm.set_index("seed")[metric] - control.set_index("seed")[metric]).dropna()
    if len(difference) < 2:
        return float("nan"), float("nan"), difference
    return float(difference.mean()), float(difference.std(ddof=1) / math.sqrt(len(difference))), difference


def verdict(arm: pd.DataFrame, control: pd.DataFrame) -> tuple:
    """-> (verdict, reason). Both frames hold the finished seeds of one arm."""
    shared = sorted(set(arm.seed) & set(control.seed))
    if len(shared) < len(SEEDS):
        return "incomplete", f"{len(shared)} of {len(SEEDS)} paired seeds"
    for metric, label in (("failed_auroc", "failed AUROC"), ("hits@100", "top 100")):
        mean, error, _ = paired(arm, control, metric)
        if mean < -STANDARD_ERRORS * error:
            return "reject", f"{label} fell by {-mean:.3f} (standard error {error:.3f})"
    mean, error, difference = paired(arm, control, "combined")
    better = int((difference > 0).sum())
    detail = f"combined {mean:+.3f} (standard error {error:.3f}), better in {better} of {len(difference)} seeds"
    if mean > STANDARD_ERRORS * error and better >= MIN_BETTER_SEEDS:
        return "accept", detail
    if mean < -STANDARD_ERRORS * error:
        return "reject", detail
    return "unclear", detail


def report(_args=None):
    results = load_results()
    if results.empty:
        print(f"no results yet in {RUNS / GROUP}")
        return 0
    done = results[results.status == "ok"]
    control = done[done.arm == "control"] if len(done) else done
    rows = []
    for arm in ARMS:
        part = done[done.arm == arm] if len(done) else done
        problems = sorted(set(results[(results.arm == arm) & (results.status != "ok")].status))
        row = {"arm": arm, "seeds": len(part), "problems": "; ".join(problems)}
        for metric in METRICS:
            row[metric] = part[metric].mean() if len(part) else float("nan")
            if arm != "control" and len(part) and len(control):
                row[f"{metric}_diff"], row[f"{metric}_diff_se"], _ = paired(part, control, metric)
        for metric in ("stop_epoch", "minutes", "peak_gpu_gb"):
            row[metric] = part[metric].mean() if len(part) else float("nan")
        row["verdict"], row["reason"] = ("reference", "") if arm == "control" else verdict(part, control)
        rows.append(row)
    table = pd.DataFrame(rows)
    RUNS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RUNS / "report.csv", index=False)

    def number(value, form="{:.3f}"):
        return "-" if pd.isna(value) else form.format(value)

    def change(row, metric):
        if pd.isna(row.get(f"{metric}_diff", float("nan"))):
            return "-"
        return f"{row[f'{metric}_diff']:+.3f} ± {row[f'{metric}_diff_se']:.3f}"

    lines = ["# Follow-up experiments: validation results", "",
             f"Paired with `control` on the same seeds. **Accept:** mean gain in combined above "
             f"{STANDARD_ERRORS:g} standard errors and positive in at least {MIN_BETTER_SEEDS} of {len(SEEDS)} "
             f"seeds. **Reject:** failed AUROC or top 100 down by more than {STANDARD_ERRORS:g} standard errors, "
             "or combined clearly down. Anything else is **unclear**.", "",
             f"An arm with no real effect still passes about 1 time in 20, so with {len(ARMS) - 1} arms expect "
             "roughly one accept or reject by chance.", "",
             "## Verdicts", "", "| arm | seeds | verdict | why | problems |", "|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['seeds']} | **{r['verdict']}** | {r['reason'] or '-'} | {r['problems'] or '-'} |"
              for r in rows]
    lines += ["", "## Means (main disease group)", "",
              "| arm | combined | AUPRC | top 10 | top 100 | MRR | median rank | failed AUROC | stop epoch | peak GB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | " + " | ".join(
            [number(r[m], "{:.0f}" if m == "median_rank" else "{:.3f}") for m in METRICS]
            + [number(r["stop_epoch"], "{:.0f}"), number(r["peak_gpu_gb"], "{:.1f}")]) + " |")
    lines += ["", "## Change against control (mean ± standard error)", "",
              "| arm | combined | top 10 | top 100 | MRR | failed AUROC |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | " + " | ".join(change(r, m) for m in
                                              ("combined", "hits@10", "hits@100", "mrr", "failed_auroc")) + " |"
              for r in rows if r["arm"] != "control"]
    if len(control):
        popular = {m: control[f"popularity_{m}"].mean() for m in
                   ("auprc", "hits@10", "hits@100", "mrr", "median_rank", "failed_auroc")}
        lines += ["", "## Popularity list on the same diseases and pairs", "",
                  "| AUPRC | top 10 | top 100 | MRR | median rank | failed AUROC |", "|---|---|---|---|---|---|",
                  f"| {popular['auprc']:.3f} | {popular['hits@10']:.3f} | {popular['hits@100']:.3f} | "
                  f"{popular['mrr']:.3f} | {popular['median_rank']:.0f} | {popular['failed_auroc']:.3f} |"]
    accepted = [r["arm"] for r in rows if r["verdict"] == "accept"]
    lines += ["", "## Next", ""]
    if accepted:
        lines.append(f"Accepted: {', '.join(accepted)}. To confirm an arm on new splits (a further round of "
                     "testing, reported beside the published result):")
        lines += ["", "```bash"] + [f"./submit.sh final {arm}" for arm in accepted] + ["```"]
    else:
        lines.append("No arm is accepted so far. The published result stays as it is.")
    lines += ["", f"Only gains of roughly {STANDARD_ERRORS:g} standard errors or more can pass with "
                  f"{len(SEEDS)} seeds: an `unclear` arm may still be slightly better or worse.", ""]
    text = "\n".join(lines)
    (RUNS / "report.md").write_text(text)
    print(text)
    print(f"saved: {RUNS / 'report.md'} and report.csv")
    return 0


# ------------------------------------------------------------------------------- final run of a chosen arm
def final_arguments(arm: str) -> list:
    """Options for pipeline.main that reproduce this arm's settings."""
    words = []
    for name, value in sorted({**BASE, **ARMS[arm]}.items()):
        if name == "kg":
            words += ["--kg", str(hp.DATA_DIR / value)]
        elif isinstance(value, bool):
            words.append(f"--{name}" if value else f"--no_{name}")
        else:
            words += [f"--{name}", str(value)]
    return words + ["--run_dir", str(RUNS / f"final_{arm}")]


def final(args):
    if args.arm not in ARMS:
        raise SystemExit(f"unknown arm '{args.arm}'; the arms are {list(ARMS)}")
    seed = args.seed
    if seed is None and os.environ.get("SLURM_ARRAY_TASK_ID") is not None:
        seed = int(os.environ["SLURM_ARRAY_TASK_ID"])
    seeds = [seed] if seed is not None else FINAL_SEEDS
    if set(seeds) - set(FINAL_SEEDS):
        raise SystemExit(f"final seeds are {FINAL_SEEDS}: new splits, not used to choose the arm")
    ensure_graph({**BASE, **ARMS[args.arm]}["kg"])
    _, device, _ = start_torch(args)
    from regimen.training import pipeline

    argv = final_arguments(args.arm) + ["--device", device.type, "--seeds", *map(str, seeds)]
    if args.max_minutes is not None:
        argv += ["--max_minutes", str(args.max_minutes)]
    pipeline.main(argv)
    print("This is a further round of testing: report it beside the published result, not instead of it.")
    return 0


def check():
    """Quick look at the environment and the graphs (no GPU needed)."""
    import importlib

    for module in ("torch", "numpy", "pandas", "pyarrow", "sklearn"):
        print(f"{module}: {importlib.import_module(module).__version__}")
    import torch

    print(f"torch CUDA build: {torch.version.cuda} (None means no NVIDIA support)")
    for name in sorted({{**BASE, **changes}["kg"] for changes in ARMS.values()}):
        ensure_graph(name)
        print(f"graph ok: {name}")
    print(f"{len(jobs())} jobs defined")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Follow-up experiments (validation), then a chosen final run.")
    p.add_argument("command", choices=("list", "run", "trial", "trials", "report", "final", "check"))
    p.add_argument("arm", nargs="?", help="for final")
    p.add_argument("--index", type=int, help="job number from 'list' (default in a Slurm array)")
    p.add_argument("--arms", nargs="+", help="run these arms")
    p.add_argument("--seeds", type=int, nargs="+", help="with --arms: only these seeds")
    p.add_argument("--seed", type=int, help="for final: one of the new seeds")
    p.add_argument("--gpu", choices=("small", "large"), help="list: only jobs of this GPU size")
    p.add_argument("--status", nargs="+", help="list: only jobs in these states, e.g. 'to do' started")
    p.add_argument("--indices", action="store_true", help="list: print only the job numbers, comma separated")
    p.add_argument("--retry_failed", action="store_true", help="run failed and out-of-memory jobs again")
    p.add_argument("--max_minutes", type=float)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    args = p.parse_args(argv)

    if args.command == "list":
        chosen = []
        for number, job in enumerate(jobs()):
            size = "large" if job.trial in LARGE else "small"
            now = state(job)
            if (args.gpu and size != args.gpu) or (args.status and not any(now.startswith(s) for s in args.status)):
                continue
            chosen.append(number)
            if not args.indices:
                print(f"{number:>3}  {job.trial:<13} seed {job.seed}  {size:<5}  {now}")
        if args.indices:
            print(",".join(map(str, chosen)))
        else:
            print(f"{len(chosen)} job(s)")
        return 0
    if args.command == "final":
        if not args.arm:
            raise SystemExit("final needs an arm name")
        return final(args)
    if args.command == "check":
        return check()
    if args.command == "trials":
        return trials_table()
    if args.command == "trial":
        return trial(args)
    if args.command == "report":
        return report()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
