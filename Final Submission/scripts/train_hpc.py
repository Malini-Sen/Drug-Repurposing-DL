"""
Training on a Slurm cluster (submit with slurm/train.slurm). Same options as train_local.py;
settings are in src/regimen/config.py. The time budget is read from Slurm (minus a margin); in a
job array each task trains the seed given by its array index.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install

import os
import sys

import torch

from regimen import config as hp
from regimen.training import pipeline
from regimen.training.gpu_hpc import time_budget_minutes

if __name__ == "__main__":
    if not torch.cuda.is_available() and "--device" not in sys.argv:
        sys.exit("No GPU visible to torch. Check the --gres line in the Slurm script and the torch install.")
    defaults = {"run_dir": hp.HPC_RUN_DIR, "max_minutes": time_budget_minutes()}
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:
        defaults["seeds"] = [int(task)]
    pipeline.main(defaults=defaults)
