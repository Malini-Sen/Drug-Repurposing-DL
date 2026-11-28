"""
AACT pipeline: raw AACT files -> cleaned drug-trial table, in one run.

Usage (already extracted):
    pip install pandas pyarrow numpy
    python aact_pipeline.py --raw path/to/AACT --out aact_out --convert-all
Usage (from the zip):
    python aact_pipeline.py --zip path/to/snapshot.zip --out aact_out --convert-all

Steps:
    1. (optional) extract the zip
    2. (optional, --convert-all) convert every table to OUT/parquet/ in chunks
    3. load the key tables and build one row per drug trial
    4. clean: phase filter, status groups, stop-reason hints, drug-name cleaning,
       primary-outcome p-values (automatic if OUT/parquet exists), review flags

Outputs (in --out):
    trials_clean.parquet            one row per trial (the main output)
    trials_clean_sample.csv         first 200 rows, openable in Excel
    drug_condition_pairs.parquet    one row per trial x drug x condition
    trials_drug.parquet             only with --save-intermediate (pre-cleaning table)

The stop-reason hints and p-value flags are rough triage for choosing what goes
to the LLM and human review. They are not final labels.
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = [
    "studies",
    "conditions",
    "browse_conditions",
    "interventions",
    "browse_interventions",
    "brief_summaries",
    "designs",
    "sponsors",
    "study_references",
    "outcomes",
    "outcome_analyses",
]


def extract(zip_path: Path, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    print(f"Extracted {zip_path.name} -> {raw_dir}")


def find_file(raw_dir: Path, table: str):
    # Files may sit in a subfolder depending on how the zip was built.
    hits = list(raw_dir.rglob(f"{table}.txt"))
    return hits[0] if hits else None


def read_table(raw_dir: Path, table: str, usecols=None) -> pd.DataFrame:
    path = find_file(raw_dir, table)
    if path is None:
        print(f"  [skip] {table}.txt not found")
        return pd.DataFrame()

    kwargs = dict(sep="|", dtype=str, low_memory=False, encoding="utf-8",
                  encoding_errors="replace")
    if usecols:
        header = pd.read_csv(path, sep="|", nrows=0, encoding="utf-8",
                             encoding_errors="replace").columns
        kwargs["usecols"] = [c for c in usecols if c in header]

    try:
        df = pd.read_csv(path, **kwargs)
    except (pd.errors.ParserError, ValueError):
        # Fallback if stray quote characters in free text break parsing.
        print(f"  [retry] {table}: parsing without quote handling")
        df = pd.read_csv(path, quoting=csv.QUOTE_NONE, **kwargs)

    print(f"  loaded {table:<22} {len(df):>10,} rows  {df.shape[1]} cols")
    return df


def convert_all(raw_dir: Path, parquet_dir: Path, chunksize: int = 500_000) -> None:
    """Convert EVERY .txt table to parquet, in chunks so big tables don't blow RAM.
    Afterwards load any table in milliseconds with pd.read_parquet(...)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.rglob("*.txt"))
    print(f"\nConverting {len(files)} tables to parquet in {parquet_dir}")
    for f in files:
        out = parquet_dir / f"{f.stem}.parquet"
        if out.exists():
            print(f"  [exists] {f.stem}")
            continue
        kwargs = dict(sep="|", dtype=str, encoding="utf-8",
                      encoding_errors="replace", chunksize=chunksize)
        writer, rows = None, 0
        try:
            try:
                reader = pd.read_csv(f, **kwargs)
                first = next(reader, None)
            except (pd.errors.ParserError, ValueError):
                kwargs["quoting"] = csv.QUOTE_NONE
                reader = pd.read_csv(f, **kwargs)
                first = next(reader, None)
            if first is None:  # empty table
                print(f"  [empty] {f.stem}")
                continue
            schema = pa.schema([(c, pa.string()) for c in first.columns])
            writer = pq.ParquetWriter(out, schema)
            chunk = first
            while chunk is not None:
                writer.write_table(pa.Table.from_pandas(
                    chunk, schema=schema, preserve_index=False))
                rows += len(chunk)
                chunk = next(reader, None)
            print(f"  {f.stem:<28} {rows:>12,} rows")
        except Exception as e:  # keep going if one table fails
            print(f"  [FAILED] {f.stem}: {e}")
        finally:
            if writer:
                writer.close()


def agg_unique(series: pd.Series) -> str:
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip()})
    return "; ".join(vals)


def build_drug_trials(t: dict) -> pd.DataFrame:
    """One row per drug/biological interventional trial."""
    studies = t["studies"].copy()

    # Keep interventional studies only.
    print("\nstudy_type values:")
    print(studies["study_type"].value_counts(dropna=False).head(5).to_string())
    print("intervention_type values:")
    print(t["interventions"]["intervention_type"].value_counts(dropna=False)
          .head(10).to_string())

    if "study_type" in studies:
        studies = studies[studies["study_type"].str.strip().str.lower()
                          == "interventional"]
    print(f"After interventional filter: {len(studies):,}")

    # Dates -> real datetimes (blank or malformed become NaT).
    for col in ["start_date", "completion_date", "study_first_submitted_date",
                "results_first_submitted_date", "results_first_posted_date"]:
        if col in studies:
            studies[col] = pd.to_datetime(studies[col], errors="coerce")

    # Drugs: keep Drug and Biological interventions only.
    iv = t["interventions"]
    iv = iv[iv["intervention_type"].str.strip().str.lower()
            .isin(["drug", "biological"])]
    print(f"Drug/biological intervention rows: {len(iv):,}")
    drugs = (iv.groupby("nct_id")["name"].agg(agg_unique)
               .rename("drugs").reset_index())
    n_drugs = (iv.groupby("nct_id")["name"].nunique()
                 .rename("n_drug_arms").reset_index())

    # Conditions: free-text and MeSH-normalised versions.
    cond = (t["conditions"].groupby("nct_id")["name"].agg(agg_unique)
              .rename("conditions").reset_index())
    mesh = (t["browse_conditions"].groupby("nct_id")["mesh_term"].agg(agg_unique)
              .rename("conditions_mesh").reset_index())

    # Short summary text (the LLM input later).
    summ = t["brief_summaries"][["nct_id", "description"]].rename(
        columns={"description": "brief_summary"})

    # Linked PubMed IDs.
    refs = t.get("study_references", pd.DataFrame())
    if not refs.empty and "pmid" in refs:
        pmids = (refs.dropna(subset=["pmid"]).groupby("nct_id")["pmid"]
                     .agg(agg_unique).rename("pmids").reset_index())
    else:
        pmids = pd.DataFrame(columns=["nct_id", "pmids"])

    df = studies.merge(drugs, on="nct_id", how="inner")  # must have a drug
    for other in [n_drugs, cond, mesh, summ, pmids]:
        df = df.merge(other, on="nct_id", how="left")

    df["has_results"] = df.get("results_first_posted_date",
                               pd.Series(index=df.index)).notna()
    return df


def sanity_report(df: pd.DataFrame) -> None:
    print("\n=== Quick look ===")
    print(f"Drug interventional trials: {len(df):,}")
    for col in ["phase", "overall_status"]:
        if col in df:
            print(f"\nBy {col}:")
            print(df[col].value_counts(dropna=False).head(12).to_string())
    if "why_stopped" in df:
        stopped = df["why_stopped"].notna().sum()
        print(f"\nTrials with why_stopped text: {stopped:,}")
    print(f"Trials with posted results:   {df['has_results'].sum():,}")


KEEP_COLS = [
    "nct_id", "brief_title", "official_title", "overall_status", "phase",
    "study_first_posted_date", "start_date", "primary_completion_date",
    "completion_date", "results_first_posted_date", "last_update_posted_date",
    "why_stopped", "enrollment", "enrollment_type", "is_fda_regulated_drug",
    "drugs", "conditions", "conditions_mesh", "brief_summary", "pmids",
    "has_results",
]
DATE_COLS = ["study_first_posted_date", "start_date", "primary_completion_date",
             "completion_date", "results_first_posted_date",
             "last_update_posted_date"]

STATUS_GROUP = {
    "COMPLETED": "completed",
    "TERMINATED": "terminated",
    "WITHDRAWN": "withdrawn",          # never enrolled: not evidence of failure
    "SUSPENDED": "suspended",
    "UNKNOWN": "unknown",
    "RECRUITING": "ongoing",
    "NOT_YET_RECRUITING": "ongoing",
    "ACTIVE_NOT_RECRUITING": "ongoing",
    "ENROLLING_BY_INVITATION": "ongoing",
}

# ---------------------------------------------------------------- drug names
NON_DRUG = re.compile(
    r"placebo|vehicle|\bsham\b|saline|sugar pill|standard of care|usual care|"
    r"best supportive care|no intervention|no treatment|observation|"
    r"\bcontrol\b|matching|dummy", re.I)
NON_DRUG_EXACT = {"water", "sterile water", "dextrose", "none", "n/a", "na",
                  "chemotherapy", "radiotherapy", "radiation", "surgery"}
DOSE = re.compile(
    r"\b\d+([.,]\d+)?\s*(mg|mcg|µg|ug|g|kg|ml|l|iu|u|units?|mmol|gy|%)"
    r"(\s*/\s*(kg|g|mg|m2|m²|day|d|ml|l|dl|h|hr|week|wk))*\b", re.I)
FREQ = re.compile(
    r"\b(q\d*[wdhm]|qd|bid|tid|qid|qod|prn|once|twice|daily|weekly|monthly|"
    r"applied|per day|per week)\b", re.I)
FORM = re.compile(
    r"\b(injection|injectable|tablets?|capsules?|ointment|cream|gel|patch|"
    r"solution|suspension|infusion|oral|intravenous|iv|subcutaneous|sc|"
    r"topical|spray|drops?|dose|high|low|medium|vaginal|nasal|intranasal|"
    r"ophthalmic|intramuscular|inhaled|rectal)\b", re.I)


def clean_one_drug(name: str):
    name = str(name).strip()
    if not name or NON_DRUG.search(name):
        return None
    name = re.sub(r"\[.*?\]|\(.*?\)", " ", name)   # brand names, codes in brackets
    name = DOSE.sub(" ", name)
    name = FREQ.sub(" ", name)
    name = FORM.sub(" ", name)
    name = re.sub(r"(?<![\w-])\d+([.,]\d+)?(?![\w-])", " ", name)  # stray numbers
    name = re.sub(r"[^\w/+\- ]", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" -/+").lower()
    if len(name) < 3 or name in NON_DRUG_EXACT:
        return None
    return name


def clean_drugs(raw) -> list:
    if not isinstance(raw, str):
        return []
    out = []
    for part in raw.split(";"):
        c = clean_one_drug(part)
        if c and c not in out:
            out.append(c)
    return out


# ---------------------------------------------------------- stop-reason hint
SAFETY = re.compile(r"safety|toxic|adverse|\bsae\b|side effect|harm|unsafe", re.I)
EFFICACY = re.compile(
    r"futil|lack of (efficacy|effect|response|benefit)|no (efficacy|benefit)|"
    r"not effective|ineffective|inadequate response|insufficient (efficacy|response)|"
    r"did not (meet|reach|show)|failed to (meet|show|demonstrate)|"
    r"no significant|lack of adequate response", re.I)
ADMIN = re.compile(
    r"fund|sponsor|business|strategic|enrol|accru|recruit|inclusion|participants?|"
    r"patients?|pi |investigator|staff|covid|pandemic|logistic|drug supply|"
    r"supply|approval|regulat|company|priorit|resource|no subjects|"
    r"withdrawn before|decision", re.I)


def stop_reason_hint(text) -> str:
    if not isinstance(text, str) or not text.strip():
        return "none"
    # remove phrases that negate the safety keyword
    t = re.sub(r"(unrelated to|not (related|due) to|no|without)\s+(any\s+)?"
               r"safety( (concerns?|issues?|reasons?))?", " ", text, flags=re.I)
    if EFFICACY.search(t):
        return "efficacy_hint"
    if SAFETY.search(t):
        return "safety_hint"
    if ADMIN.search(t):
        return "administrative_hint"
    return "other_unclear"


# ------------------------------------------------------ primary-outcome p-vals
def primary_p_values(pq_dir: Path) -> pd.DataFrame:
    oa_path, o_path = pq_dir / "outcome_analyses.parquet", pq_dir / "outcomes.parquet"
    if not (oa_path.exists() and o_path.exists()):
        print("  [skip] outcome parquet files not found; no p-value columns")
        return pd.DataFrame()
    oa = pd.read_parquet(oa_path)
    o = pd.read_parquet(o_path)
    need = {"outcome_id", "p_value"}
    if not need <= set(oa.columns) or not {"id", "outcome_type"} <= set(o.columns):
        print("  [skip] expected columns missing; no p-value columns")
        return pd.DataFrame()
    o = o[o["outcome_type"].str.upper() == "PRIMARY"][["id", "nct_id"]]
    m = oa[["outcome_id", "p_value"]].merge(o, left_on="outcome_id", right_on="id")
    m["p"] = pd.to_numeric(
        m["p_value"].astype(str).str.replace(r"[<>=\s]", "", regex=True),
        errors="coerce")
    g = m.groupby("nct_id").agg(
        n_primary_analyses=("outcome_id", "size"),
        n_primary_with_p=("p", "count"),
        min_primary_p=("p", "min"),
        max_primary_p=("p", "max"))
    g["primary_all_nonsig"] = (g["n_primary_with_p"] > 0) & (g["min_primary_p"] >= 0.05)
    g["primary_any_sig"] = g["min_primary_p"] < 0.05
    print(f"  p-values found for {len(g):,} trials")
    return g.reset_index()



# ------------------------------------------------------------ cleaning driver
def clean_trials(df: pd.DataFrame, phases: str, pq_dir):
    df = df[[c for c in KEEP_COLS if c in df.columns]].copy()
    for c in DATE_COLS:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    df["enrollment"] = pd.to_numeric(df.get("enrollment"), errors="coerce")
    df["has_results"] = df["has_results"].astype(str).str.lower().eq("true")

    if phases != "all":
        keep = {"PHASE2", "PHASE2/PHASE3", "PHASE3"}
        df = df[df["phase"].isin(keep)]
        print(f"After phase 2/3 filter: {len(df):,}")

    df["status_group"] = df["overall_status"].map(STATUS_GROUP).fillna("other")
    df["stop_reason_hint"] = df["why_stopped"].map(stop_reason_hint)

    df = df.rename(columns={"drugs": "drugs_raw"})
    df["drug_list"] = df["drugs_raw"].map(clean_drugs)
    df["drugs_clean"] = df["drug_list"].map("; ".join)
    df["n_drugs_clean"] = df["drug_list"].map(len)
    n0 = len(df)
    df = df[df["n_drugs_clean"] > 0]
    print(f"Dropped {n0 - len(df):,} trials with no real drug after cleaning "
          f"(placebo-only etc.)")

    if pq_dir is not None and pq_dir.exists():
        print("\nPrimary-outcome p-values:")
        pv = primary_p_values(pq_dir)
        if not pv.empty:
            df = df.merge(pv, on="nct_id", how="left")
    else:
        print("\n[skip] no parquet folder; run with --convert-all for p-values")

    results_ok = df["status_group"].eq("completed") & df["has_results"]
    stopped_ok = df["status_group"].eq("terminated") & \
        df["stop_reason_hint"].isin(["efficacy_hint", "other_unclear", "safety_hint"])
    df["review_candidate"] = results_ok | stopped_ok
    df["review_reason"] = np.select(
        [results_ok, stopped_ok], ["completed_with_results", "terminated_with_reason"],
        default="")

    pairs = df[["nct_id", "drug_list", "conditions", "status_group",
                "start_date", "review_candidate"]].copy()
    pairs["condition"] = pairs["conditions"].fillna("").str.split(";")
    pairs = pairs.explode("drug_list").explode("condition")
    pairs["condition"] = pairs["condition"].str.strip()
    pairs = pairs.rename(columns={"drug_list": "drug"}).dropna(subset=["drug"])
    pairs = pairs[pairs["condition"] != ""].drop(columns="conditions")

    return df.drop(columns="drug_list"), pairs, results_ok


def final_report(df, pairs, results_ok) -> None:
    print("\n=== Summary ===")
    print(f"Clean trials: {len(df):,}   drug-condition pairs: {len(pairs):,}")
    print("\nstatus_group:\n" + df["status_group"].value_counts().to_string())
    print("\nstop_reason_hint (stopped trials only):\n" +
          df.loc[df["why_stopped"].notna(), "stop_reason_hint"]
          .value_counts().to_string())
    print(f"\nreview candidates: {int(df['review_candidate'].sum()):,}")
    if "primary_all_nonsig" in df:
        n = int((results_ok.loc[df.index] & df["primary_all_nonsig"].fillna(False)).sum())
        print(f"completed w/ results, all primary p >= 0.05: {n:,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="AACT zip (not needed if you pass --raw)")
    ap.add_argument("--raw", type=Path,
                    help="folder with already-extracted .txt files; skips extraction")
    ap.add_argument("--out", default="aact_out", type=Path)
    ap.add_argument("--convert-all", action="store_true",
                    help="convert every table to OUT/parquet/ (needed for p-values)")
    ap.add_argument("--phases", default="2,3",
                    help="'2,3' (default: PHASE2, PHASE2/PHASE3, PHASE3) or 'all'")
    ap.add_argument("--save-intermediate", action="store_true",
                    help="also save the pre-cleaning table as trials_drug.parquet")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.raw:
        raw_dir = args.raw
    else:
        if not args.zip:
            raise SystemExit("Provide --zip, or --raw if already extracted.")
        raw_dir = args.out / "raw"
        extract(args.zip, raw_dir)

    pq_dir = args.out / "parquet"
    if args.convert_all:
        convert_all(raw_dir, pq_dir)

    print("\nLoading tables:")
    tables = {name: read_table(raw_dir, name) for name in TABLES}
    if tables["studies"].empty:
        raise SystemExit("studies.txt not found; check the folder contents.")

    df = build_drug_trials(tables)
    sanity_report(df)
    if args.save_intermediate:
        df.to_parquet(args.out / "trials_drug.parquet", index=False)

    print("\n--- Cleaning ---")
    df, pairs, results_ok = clean_trials(df, args.phases, pq_dir)

    df.to_parquet(args.out / "trials_clean.parquet", index=False)
    df.head(200).to_csv(args.out / "trials_clean_sample.csv", index=False)
    pairs.to_parquet(args.out / "drug_condition_pairs.parquet", index=False)
    final_report(df, pairs, results_ok)
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()