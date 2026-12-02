"""
Local training: split, train and test over the seeds in config.py. Settings: src/regimen/config.py

    python scripts/train_local.py                              # uses config.KG_PATH, writes runs/local
    python scripts/train_local.py --kg data/Dataset_v3_pheno --run_dir runs/exp1
    python scripts/train_local.py --help                       # all options

Run the same command again to resume. On an AMD laptop GPU the set-up in
src/regimen/training/gpu_local.py runs first; on other machines torch uses CUDA or the CPU.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install

import os

from regimen import config as hp

if "SLURM_JOB_ID" not in os.environ and not os.environ.get("REGIMEN_NO_AMD_SETUP"):
    from regimen.training import gpu_local  # noqa: F401  (must come before torch is imported)

from regimen.training import pipeline  # noqa: E402

if __name__ == "__main__":
    pipeline.main(defaults={"run_dir": hp.LOCAL_RUN_DIR, "max_minutes": hp.LOCAL_MAX_MINUTES})
