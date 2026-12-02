"""
Downloads the Open Targets tables that build_kg.py reads into  raw/<release>/<table>/.
Files already present with the right size are skipped. Of baseline_expression (large, mostly
single-cell data) only the files that can contain the GTEx tissue data are fetched.

    python "data_pipeline/download_ot.py"
"""
import argparse
import io
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

TABLES = (
    "disease", "drug_molecule", "drug_mechanism_of_action", "target", "clinical_report",
    "clinical_indication", "clinical_target", "association_by_datasource_direct", "interaction",
    "disease_hpo", "disease_phenotype", "baseline_expression",  # only needed for build_kg.py --add
)
WANTED_SOURCE = {"baseline_expression": ("datasourceId", "gtex")}  # table -> (column, value to keep)
RAW_DIR = Path(__file__).resolve().parent / "raw"  # git-ignored (1.4 GB)


def _open(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": "research-client", **(headers or {})})
    return urllib.request.urlopen(request, timeout=900)


def _fetch(url: str, path: Path):
    size = int(_open(url, {"Range": "bytes=0-0"}).headers["Content-Range"].split("/")[1])
    if path.exists() and path.stat().st_size == size:
        return
    part = path.with_suffix(".part")
    with _open(url) as source, open(part, "wb") as target:
        while block := source.read(1 << 20):
            target.write(block)
    if part.stat().st_size != size:
        raise SystemExit(f"{path}: incomplete download, run again")
    os.replace(part, path)


def _may_contain(url: str, column: str, value: str) -> bool:
    """Reads only the parquet footer: can this file have rows with column == value?"""
    length = int.from_bytes(_open(url, {"Range": "bytes=-8"}).read()[:4], "little")
    footer = _open(url, {"Range": f"bytes=-{length + 8}"}).read()
    metadata = pq.read_metadata(io.BytesIO(b"PAR1" + footer))
    index = metadata.schema.to_arrow_schema().get_field_index(column)
    for group in range(metadata.num_row_groups):
        statistics = metadata.row_group(group).column(index).statistics
        if statistics is None or not statistics.has_min_max or statistics.min <= value <= statistics.max:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Download Open Targets tables.")
    parser.add_argument("--release", default="26.09")
    args = parser.parse_args()
    base = f"https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/{args.release}/output/"
    for table in TABLES:
        folder = RAW_DIR / args.release / table
        folder.mkdir(parents=True, exist_ok=True)
        listing = _open(f"{base}{table}/").read().decode()
        names = re.findall(r'href="([A-Za-z0-9_.\-]+\.parquet)"', listing)
        if not names:
            raise SystemExit(f"no parquet files listed for {table}")
        if table in WANTED_SOURCE:
            names = [n for n in names if _may_contain(f"{base}{table}/{n}", *WANTED_SOURCE[table])]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda name: _fetch(f"{base}{table}/{name}", folder / name), names))
        print(f"{table}: {len(names)} file(s)", flush=True)
    print(f"saved in {RAW_DIR / args.release}")


if __name__ == "__main__":
    main()
