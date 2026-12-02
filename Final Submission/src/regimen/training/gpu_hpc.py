"""
Time budget for Slurm jobs. The budget
is read from Slurm when available, minus a margin; otherwise a fallback safe for a 2 hour
job. In a job array, each task trains the seed given by its array index.
"""
import os
import sys
import time

from regimen import config as hp


def time_budget_minutes() -> float:
    end = os.environ.get("SLURM_JOB_END_TIME")  # unix time, set by recent Slurm versions
    if end and end.isdigit():
        return max((int(end) - time.time()) / 60 - hp.HPC_MARGIN_MINUTES, 1)
    return hp.HPC_FALLBACK_MINUTES
