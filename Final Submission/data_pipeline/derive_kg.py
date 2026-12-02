"""
Makes a copy of a graph without some relations (used by the `no_ppi` and `no_phenotype` arms).

    python data_pipeline/derive_kg.py data/Dataset_v3_pheno data/Dataset_v3_pheno_no_ppi --drop gene_interacts_gene
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install

import sys

from regimen.data.derive import main

if __name__ == "__main__":
    sys.exit(main())
