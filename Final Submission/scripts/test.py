"""
Test saved models on their held-out pairs (needs best.pt, config.json and split.parquet per seed).

    python scripts/test.py --run_dir checkpoints/final_auto
    python scripts/test.py --run_dir runs/exp1 --summary_only
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install

import os

if "SLURM_JOB_ID" not in os.environ and not os.environ.get("REGIMEN_NO_AMD_SETUP"):
    from regimen.training import gpu_local  # noqa: F401  (must come before torch is imported)

from regimen.testing.run_test import main  # noqa: E402

if __name__ == "__main__":
    main()
