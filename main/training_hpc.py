"""
Training on the Plaksha HPC cluster (submit with training_hpc.slurm).

Takes the same options as training_local.py; settings are in config.py. The time budget
is read from Slurm when available, minus a margin; otherwise a fallback safe for a 2 hour
job. In a job array, each task trains the seed given by its array index.
"""
import os
import sys
import time

import torch

import config as hp
import pipeline


def time_budget_minutes() -> float:
    end = os.environ.get("SLURM_JOB_END_TIME")  # unix time, set by recent Slurm versions
    if end and end.isdigit():
        return max((int(end) - time.time()) / 60 - hp.HPC_MARGIN_MINUTES, 1)
    return hp.HPC_FALLBACK_MINUTES


if __name__ == "__main__":
    if not torch.cuda.is_available() and "--device" not in sys.argv:
        sys.exit("No GPU visible to torch. Check the --gres line in the Slurm script and the torch install.")
    defaults = {"run_dir": hp.HPC_RUN_DIR, "max_minutes": time_budget_minutes()}
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:
        defaults["seeds"] = [int(task)]
    pipeline.main(defaults=defaults)
