"""
Runs the whole procedure of README_sweep.md unattended, on this machine:

    1. compare setups            (validation)
    2. pick the base setup
    3. tune hyperparameters      (validation)
    4. try the helpful changes together, then pick the final settings
    5. train them on new splits  (seeds 5-9, tested)
    6. test every model          (test_all.py)

    ./overnight.sh               # recommended: keeps the laptop awake, survives closing VSCode
    python experiments/overnight.py          # the same in the foreground

Every training job runs in its own process, so one crash does not stop the rest. Run it again
to resume: finished work is skipped and earlier decisions are kept.
Progress and decisions: runs/overnight_summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install


import argparse
import json
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd

from regimen import config as hp
import sweep
import test_all

PROJECT = hp.PROJECT_DIR
STATE_FILE = PROJECT / "runs" / "overnight_state.json"
SUMMARY_FILE = PROJECT / "runs" / "overnight_summary.md"
FINAL_DIR = PROJECT / "runs" / "final_auto"

# When several setups are within sweep.NOISE of the best, the first one in this list wins (simplest first)
PREFERENCE = ("no_trials", "base", "tissue", "trials_positive", "no_features")
# minutes after which a job is considered hung, stopped and skipped
JOB_MINUTES, LARGE_JOB_MINUTES, FINAL_MINUTES, TEST_MINUTES = 75, 150, 6 * 60, 5 * 60

stopping = False
child = None


def say(message: str):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _stop(signum, _frame):
    """Ctrl+C or kill: let the running job save, then end."""
    global stopping
    stopping = True
    say("stop requested: the current job will save and end")
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGTERM)


def run(command: list, minutes: float) -> bool:
    """Runs `python <command>` in its own process. True if it ended without error."""
    global child
    say("python " + " ".join(command))
    child = subprocess.Popen([sys.executable, "-u", *command], cwd=PROJECT)
    try:
        return child.wait(timeout=minutes * 60) == 0
    except subprocess.TimeoutExpired:
        say(f"still running after {minutes:.0f} minutes: stopping it")
        child.send_signal(signal.SIGTERM)  # training saves and ends
        try:
            child.wait(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return False


# ------------------------------------------------------------------------------- state and summary
def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"decisions": [], "problems": []}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))
    write_summary(state)


def note(state: dict, key: str, message: str):
    say(message)
    if message not in state[key]:
        state[key].append(message)
    save_state(state)


def write_summary(state: dict):
    lines = ["# Overnight run", "", f"Updated {datetime.now():%d %B %Y %H:%M}. Status: "
             f"**{state.get('status', 'running')}**", "", "## Decisions"]
    lines += [f"- {d}" for d in state["decisions"]] or ["- none yet"]
    if state["problems"]:
        lines += ["", "## Problems"] + [f"- {p}" for p in state["problems"]]
    results = sweep.load_results()
    if not results.empty:
        table = sweep.trial_table(results).sort_values(["group", "combined"], ascending=[True, False])
        lines += ["", "## Validation results", "",
                  "| group | trial | seeds | combined | main AUPRC | top 100 | failed AUROC | top-50 (all) | warnings |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in table.iterrows():
            values = ["-" if pd.isna(r[c]) else f"{r[c]:.3f}"
                      for c in ("combined", "auprc", "hits@100", "failed_auroc", "all_p@50")]
            lines.append(f"| {r['group']} | {r.trial} | {len(r.seeds)} | " + " | ".join(values)
                         + f" | {r.warnings or r.problems} |")
    final = FINAL_DIR / "summary.csv"
    if final.exists():
        summary = pd.read_csv(final).set_index(["view", "subset"])
        lines += ["", "## Final test: chosen settings on new splits (main disease group)", "",
                  "| metric | model | popularity list |", "|---|---|---|"]
        for label, view, metric in (("AUPRC", "pairs", "auprc"), ("AUROC", "pairs", "auroc"),
                                    ("top 10", "ranking", "hits@10"), ("top 100", "ranking", "hits@100"),
                                    ("median rank", "ranking", "median_rank")):
            model_row = (view, "main" if view == "pairs" else "model_main")
            popular_row = (view, "popularity_main")
            cells = []
            for row in (model_row, popular_row):
                if row in summary.index and f"{metric}_mean" in summary:
                    mean, std = summary.loc[row, f"{metric}_mean"], summary.loc[row, f"{metric}_std"]
                    form = "{:.0f}" if metric == "median_rank" else "{:.3f}"
                    cells.append(form.format(mean) + ("" if pd.isna(std) else " ± " + form.format(std)))
                else:
                    cells.append("-")
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        seeds = len(list(FINAL_DIR.glob("seed_*/test_metrics.json")))
        lines += ["", f"From {seeds} seed(s) in `runs/final_auto/`. Test pairs overlap partly with earlier runs: "
                      "report this as a second round of testing."]
    lines += ["", "All models: `runs/test_all.csv`. Sweep details: `python experiments/sweep.py --report`.", ""]
    SUMMARY_FILE.write_text("\n".join(lines))


# ------------------------------------------------------------------------------- steps
def run_stage(state: dict, stage: str, base: str, skip_large: bool = False):
    jobs = sweep.stage_jobs(stage, base, sweep.SEEDS)
    # the trials that need the most memory go last, so a problem with them cannot hold up the others
    order = sorted(range(len(jobs)), key=lambda i: jobs[i].trial in sweep.NEEDS_MEMORY)
    for number, index in enumerate(order, start=1):
        job = jobs[index]
        if stopping:
            return
        large = job.trial in sweep.NEEDS_MEMORY
        if large and skip_large:
            note(state, "problems", f"left out because of --skip_large: {job.trial}")
            continue
        record = job.folder / "val.json"
        if record.exists():
            status = json.loads(record.read_text())["status"]
            if status != "ok":
                note(state, "problems", f"{job.group}/{job.trial} seed {job.seed}: {status}")
            continue
        say(f"--- {stage} job {number} of {len(jobs)}: {job.trial}, seed {job.seed}")
        minutes = LARGE_JOB_MINUTES if large or stage == "combined" else JOB_MINUTES
        ok = run(["experiments/sweep.py", "--stage", stage, "--base", base, "--index", str(index)], minutes)
        if stopping:
            return
        if not record.exists():
            note(state, "problems", f"{job.group}/{job.trial} seed {job.seed} did not finish"
                 + ("" if ok else " (error, crash or time limit)"))
        else:
            status = json.loads(record.read_text())["status"]
            if status != "ok":
                note(state, "problems", f"{job.group}/{job.trial} seed {job.seed}: {status}")
        write_summary(state)


def complete_trials(groups) -> pd.DataFrame:
    """Trials of these groups that finished every seed."""
    results = sweep.load_results()
    if results.empty:
        return results
    table = sweep.trial_table(results)
    return table[table.group.isin(groups) & (table.seeds.map(len) >= len(sweep.SEEDS))]


def choose_base():
    """-> (setup name, explanation) or (None, why not)."""
    table = complete_trials(["setups"])
    if table.empty:
        return None, "no setup finished all its seeds"
    usable = table[table.warnings == ""]
    if usable.empty:
        return None, ("every setup has a warning (" + "; ".join(f"{r.trial}: {r.warnings}" for r in table.itertuples())
                      + "). Tuning was not started: look at failed_auroc and all_p@50 first")
    best = usable.combined.max()
    close = usable[usable.combined >= best - sweep.NOISE]
    order = {name: i for i, name in enumerate(PREFERENCE)}
    chosen = min(close.trial, key=lambda name: order.get(name, len(order)))
    tied = [t for t in close.trial if t != chosen]
    score = float(close.set_index("trial").combined[chosen])
    why = f"base setup: **{chosen}** (validation combined {score:.3f})"
    if tied:
        why += f"; within {sweep.NOISE} of {', '.join(tied)}, chosen by the preference order"
    return chosen, why


def choose_final(base: str):
    """The base setup, unless an unflagged tuned trial beats it by more than the noise level."""
    table = complete_trials(["setups", f"hparams_{base}", f"combined_{base}"])
    reference = table[(table.group == "setups") & (table.trial == base)].iloc[0]
    tuned = table[(table.group != "setups") & (table.warnings == "")]
    if len(tuned):
        best = tuned.loc[tuned.combined.idxmax()]
        if best.combined - reference.combined > sweep.NOISE:
            return best, (f"final settings: **{best.group}/{best.trial}** (validation combined {best.combined:.3f}, "
                          f"base {reference.combined:.3f})")
    return reference, (f"final settings: the base setup **{base}** (no tuned trial beat {reference.combined:.3f} "
                       f"by more than {sweep.NOISE} without a warning)")


def final_command(settings: dict) -> list:
    words = shlex.split(sweep.training_command(settings))[1:]  # drop "python"
    words[words.index("--run_dir") + 1] = str(FINAL_DIR)
    return words


def record_headline(row):
    """Notes the validation choice for test_all.py, before any test result exists."""
    if test_all.CHOICE_FILE.exists():
        return
    body = {"model": f"sweep/{row['group']}/{row['trial']}", "validation_combined": float(row["combined"]),
            "warnings": row["warnings"], "seeds": row["seeds"], "settings": json.loads(row["settings"]),
            "chosen_by": "overnight.py"}
    test_all.CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    test_all.CHOICE_FILE.write_text(json.dumps(body, indent=2))


def pipeline_steps(state: dict, args) -> str:
    """-> final status text."""
    say("step 1: compare setups")
    run_stage(state, "setups", "base")
    if stopping:
        return "stopped"

    if "base" not in state:
        base, why = choose_base()
        if base is None:
            note(state, "decisions", why)
            return "ended early: no base setup could be chosen"
        state["base"] = base
        note(state, "decisions", why)
    base = state["base"]

    if "final" not in state:
        say(f"step 2: tune hyperparameters on '{base}'")
        run_stage(state, "hparams", base, args.skip_large)
        if stopping:
            return "stopped"
        winners = sweep.winning_changes(base)
        if len(winners) >= 2:
            say(f"step 3: try together: {', '.join(winners)}")
            run_stage(state, "combined", base)
        else:
            say(f"step 3 skipped: {len(winners)} change(s) beat the base, nothing to combine")
        if stopping:
            return "stopped"
        row, why = choose_final(base)
        record_headline(row)
        state["final"] = json.loads(row["settings"])
        note(state, "decisions", why)
    say("step 4: train the final settings on new splits")
    command = final_command(state["final"])
    note(state, "decisions", "final training: `python " + " ".join(command) + "`")
    if not (FINAL_DIR / "summary.csv").exists() or len(list(FINAL_DIR.glob("seed_*/test_metrics.json"))) < 5:
        for attempt in (1, 2):  # a second attempt resumes where the first stopped
            run(command, FINAL_MINUTES)
            if stopping:
                return "stopped"
            if len(list(FINAL_DIR.glob("seed_*/test_metrics.json"))) >= 5:
                break
            note(state, "problems", f"final training attempt {attempt} did not finish all 5 seeds")
    write_summary(state)

    if not args.skip_test_all:
        say("step 5: test every model")
        if not run(["experiments/test_all.py", "--runs", str(FINAL_DIR)], TEST_MINUTES):
            note(state, "problems", "test_all.py did not finish: run it again with "
                                    f"python experiments/test_all.py --runs {FINAL_DIR}")
    if stopping:
        return "stopped"
    done = len(list(FINAL_DIR.glob("seed_*/test_metrics.json")))
    return "finished" if done >= 5 else f"finished, but only {done} of 5 final seeds were tested"


def main(argv=None):
    global stopping
    p = argparse.ArgumentParser(description="Run setups, tuning, final training and testing unattended.")
    p.add_argument("--skip_test_all", action="store_true", help="do not test every sweep model at the end")
    p.add_argument("--skip_large", action="store_true",
                   help=f"leave out the trials that may not fit on this GPU: {', '.join(sweep.NEEDS_MEMORY)}")
    args = p.parse_args(argv)
    stopping = False
    for name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, name), _stop)

    started = time.monotonic()
    state = load_state()
    state["status"] = "running"
    state["problems"] = []  # problems are collected afresh each time
    save_state(state)
    try:
        state["status"] = pipeline_steps(state, args)
    except BaseException as error:
        state["status"] = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        if state["status"] == "stopped":
            state["status"] = "stopped: run it again to resume"
        save_state(state)
        say(f"{state['status']} after {(time.monotonic() - started) / 3600:.1f} hours. Read {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
