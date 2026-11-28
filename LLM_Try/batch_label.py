"""
Batch labelling: for every trial in trials_clean, fetch its linked PubMed paper(s),
ask an LLM whether the trial met its primary endpoint, and combine the answers.

The LLM is a swappable backend (see llm_backend.py). This script never calls a model
directly.

Usage:
    # whole parquet, local BioMedLM on your GPU
    HIP_VISIBLE_DEVICES=1 HSA_OVERRIDE_GFX_VERSION=11.0.0 python batch_label.py \
        --in aact_out/trials_clean.parquet --out aact_out \
        --backend biomedlm --model /home/hussein/biomedlm_fp16 --email you@example.com

    # the 200-row CSV instead
    python batch_label.py --in trials_clean_sample.csv --out out200 --backend biomedlm ...

    # test the plumbing without a model
    python batch_label.py --in trials_clean_sample.csv --out out200 --backend stub

    # a general-purpose LLM
    python batch_label.py --in ... --backend anthropic --model claude-sonnet-5-5

    # smaller runs
    --scope unscored     only review candidates without a primary p-value
    --scope review       only review candidates
    --limit 20           first 20 trials
    --gold gold.csv      hand-labelled papers (columns: pmid, expected) -> accuracy report

Outputs (in --out):
    pubmed_cache.json       abstracts already fetched (reused on reruns)
    paper_results.jsonl     one line per paper (also the resume checkpoint)
    paper_results.csv       same, as a table
    trial_results.parquet / .csv   one row per trial (the main output)

Labels here are TRIAGE for human review, not final negatives.
"""
import argparse
import json
import re
import time
import urllib.error
from pathlib import Path

import pandas as pd

import llm_backend as lb
import pubmed_fetch as pf
import pubmed_label as pl


# --------------------------------------------------------------- small helpers
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def truthy(v) -> bool:
    return str(v).strip().lower() == "true"


def load_input(path: Path) -> pd.DataFrame:
    return (pd.read_parquet(path) if path.suffix == ".parquet"
            else pd.read_csv(path, low_memory=False))


def split_pmids(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return []
    return [p for p in re.split(r"[;,\s]+", str(s)) if p.isdigit()]


# ------------------------------------------------------------ trial -> PMIDs
def trial_pmids(df: pd.DataFrame, refs_path: Path, include_background: bool):
    """nct_id -> [pmids]. Uses AACT study_references (results papers only) if available."""
    if refs_path.exists():
        refs = pd.read_parquet(refs_path)
        if {"nct_id", "pmid"} <= set(refs.columns):
            refs = refs.dropna(subset=["pmid"])
            if "reference_type" in refs.columns and not include_background:
                before = len(refs)
                refs = refs[refs["reference_type"].astype(str).str.upper() == "RESULT"]
                print(f"study_references: kept {len(refs):,} of {before:,} "
                      f"references typed RESULT")
            m = refs.groupby("nct_id")["pmid"].apply(
                lambda s: sorted({p for x in s for p in split_pmids(x)})).to_dict()
            return {n: m.get(n, []) for n in df["nct_id"]}
    print("[warn] study_references.parquet not found; using the pmids column of the "
          "input, which can include background papers that do not report results.")
    return {r["nct_id"]: split_pmids(r.get("pmids")) for _, r in df.iterrows()}


# -------------------------------------------------------------------- PubMed
def fetch_abstracts(pmids, cache_path: Path, email, api_key):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [p for p in pmids if p not in cache]
    print(f"PubMed: {len(pmids):,} papers needed, {len(missing):,} not in cache")
    pause = 0.12 if api_key else 0.4
    for i in range(0, len(missing), 100):
        chunk, xml = missing[i:i + 100], None
        for attempt in range(3):
            try:
                xml = pf.fetch_xml(chunk, email, api_key)
                break
            except (urllib.error.HTTPError, urllib.error.URLError) as e:
                print(f"  fetch problem ({e}); retry {attempt + 1}/3")
                time.sleep(2 ** attempt)
        if xml is None:
            continue
        got = {}
        for p in pf.parse_articles(xml):
            got[p["pmid"]] = p
        for pm in chunk:
            cache[pm] = got.get(pm, {"pmid": pm, "title": "", "abstract": "",
                                     "journal": "", "year": ""})
        cache_path.write_text(json.dumps(cache))
        time.sleep(pause)
        print(f"  fetched {min(i + 100, len(missing)):,}/{len(missing):,}")
    return cache


# ------------------------------------------------------------ judge one paper
def judge_paper(backend, paper, all_sentences):
    abstract = paper.get("abstract", "")
    parsed = pl.parse_sentences(abstract)
    sents = pl.select_outcome(parsed, all_sentences)
    if backend.max_input_tokens:
        sents = pl.fit_to_budget(paper.get("title", ""), sents,
                                 backend.max_input_tokens, backend.count_tokens)
    text = pl.join(paper.get("title", ""), sents)
    res = backend.judge(text)
    base = lb.keyword_baseline(text)
    probs = res.probs or {}
    return {
        "pmid": paper["pmid"], "title": paper.get("title", ""),
        "answer": res.answer, "label": pl.map_label(res.answer, abstract),
        "p_yes": probs.get("yes"), "p_no": probs.get("no"),
        "p_unclear": probs.get("unclear"),
        "quote": res.quote,
        "quote_verified": (norm(res.quote) in norm(abstract)) if res.quote else None,
        "reason": res.reason, "baseline_answer": base,
        "baseline_label": pl.map_label(base, abstract),
        "n_sentences_used": len(sents), "n_sentences_total": len(parsed), "error": None}


def aggregate(answers):
    y, n = "yes" in answers, "no" in answers
    if y and n:
        return "unclear", True
    return ("no" if n else "yes" if y else "unclear"), False


def pvalue_agreement(answer, row):
    allns, anys = truthy(row.get("primary_all_nonsig")), truthy(row.get("primary_any_sig"))
    if answer == "no":
        return "agree" if allns else "disagree" if anys else "n/a"
    if answer == "yes":
        return "agree" if anys else "disagree" if allns else "n/a"
    return "n/a"


# ---------------------------------------------------------------------- gold
def evaluate(paper_df, gold_path):
    g = pd.read_csv(gold_path, dtype=str)
    if not {"pmid", "expected"} <= set(g.columns):
        print("[gold] file needs columns: pmid, expected")
        return
    m = g.merge(paper_df, on="pmid", how="inner")
    print(f"\n=== Gold evaluation on {len(m)} hand-labelled papers ===")
    for name, col in [("LLM", "label"), ("keyword baseline", "baseline_label")]:
        print(f"{name:<18} accuracy {(m[col] == m['expected']).mean():.2f}")
    print("\nLLM confusion (rows = expected, columns = predicted):")
    print(pd.crosstab(m["expected"], m["label"]).to_string())


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path,
                    default=Path("aact_out/trials_clean.parquet"))
    ap.add_argument("--out", type=Path, default=Path("aact_out"))
    ap.add_argument("--parquet-dir", type=Path, default=None,
                    help="AACT parquet folder (default OUT/parquet)")
    ap.add_argument("--backend", default="stub", choices=list(lb.BACKENDS))
    ap.add_argument("--model", default=None,
                    help="model path/id for the backend (BioMedLM folder, Claude model)")
    ap.add_argument("--margin", type=float, default=0.2,
                    help="biomedlm: yes/no gap below this is 'unclear'")
    ap.add_argument("--scope", choices=["all", "review", "unscored"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all-sentences", action="store_true")
    ap.add_argument("--include-background", action="store_true",
                    help="also use papers not typed RESULT in study_references")
    ap.add_argument("--max-papers", type=int, default=3, help="papers per trial")
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--email")
    ap.add_argument("--api-key")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_input(args.inp)
    print(f"Input: {len(df):,} trials from {args.inp}")
    if args.scope != "all":
        m = df["review_candidate"].map(truthy)
        if args.scope == "unscored" and "min_primary_p" in df:
            m &= pd.to_numeric(df["min_primary_p"], errors="coerce").isna()
        df = df[m]
        print(f"Scope '{args.scope}': {len(df):,} trials")
    if args.limit:
        df = df.head(args.limit)

    pq = args.parquet_dir or (args.out / "parquet")
    t2p = trial_pmids(df, Path(pq) / "study_references.parquet", args.include_background)
    t2p = {n: ps[:args.max_papers] for n, ps in t2p.items()}
    pmids = sorted({p for ps in t2p.values() for p in ps})
    gold_pmids = []
    if args.gold:
        gold_pmids = pd.read_csv(args.gold, dtype=str)["pmid"].dropna().tolist()
        pmids = sorted(set(pmids) | set(gold_pmids))
    print(f"Trials with at least one PMID: {sum(bool(v) for v in t2p.values()):,}; "
          f"papers to judge: {len(pmids):,}")

    cache = fetch_abstracts(pmids, args.out / "pubmed_cache.json",
                            args.email, args.api_key)
    if pmids and not any(cache.get(p, {}).get("abstract") for p in pmids):
        print("[warn] no abstracts available. Is NCBI reachable? Try --email you@x.com")
    backend = lb.get_backend(args.backend, args.model, args.margin)
    key = f"{backend.name}|{args.model}|{args.all_sentences}|{args.margin}"

    jl = args.out / "paper_results.jsonl"
    done = {}
    if jl.exists() and not args.no_resume:
        for line in jl.read_text().splitlines():
            r = json.loads(line)
            if r.get("key") == key and r["answer"] not in ("fetch_failed", "error"):
                done[r["pmid"]] = r      # failed ones are retried
        print(f"Resuming: {len(done):,} papers already judged with these settings")
    elif jl.exists():
        jl.unlink()

    todo = [p for p in pmids if p not in done]
    with open(jl, "a", encoding="utf-8") as fh:
        for i, pm in enumerate(todo, 1):
            paper = cache.get(pm)
            if paper is None:
                rec = {"pmid": pm, "answer": "fetch_failed", "label": "fetch_failed",
                       "error": "could not fetch from PubMed (network?)"}
            elif not paper.get("abstract"):
                rec = {"pmid": pm, "answer": "no_abstract", "label": "no_abstract",
                       "error": None}
            else:
                try:
                    rec = judge_paper(backend, paper, args.all_sentences)
                except Exception as e:          # keep the batch going
                    rec = {"pmid": pm, "answer": "error", "label": "error",
                           "error": f"{type(e).__name__}: {e}"[:300]}
            rec["key"] = key
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[pm] = rec
            if i % 25 == 0 or i == len(todo):
                print(f"  judged {i}/{len(todo)}")

    paper_df = pd.DataFrame([done[p] for p in pmids if p in done])
    paper_df.to_csv(args.out / "paper_results.csv", index=False)

    rows = []
    keep = [c for c in ["drugs_clean", "conditions", "overall_status", "status_group",
                        "why_stopped", "stop_reason_hint", "min_primary_p",
                        "primary_all_nonsig", "primary_any_sig", "review_candidate"]
            if c in df.columns]
    for _, r in df.iterrows():
        ps = t2p.get(r["nct_id"], [])
        recs = [done[p] for p in ps if p in done]
        used = [x for x in recs if x["answer"] in lb.ANSWERS]
        out = {"nct_id": r["nct_id"], **{c: r[c] for c in keep},
               "pmids_used": "; ".join(ps), "n_papers_judged": len(used)}
        if not ps:
            out["llm_status"] = "no_pmid"
        elif not used:
            kinds = {x["answer"] for x in recs}
            out["llm_status"] = ("fetch_failed" if "fetch_failed" in kinds
                                 else "error" if "error" in kinds else "no_abstract")
        else:
            ans, conflict = aggregate([x["answer"] for x in used])
            first = next((x for x in used if x["answer"] == ans), used[0])
            out.update({
                "llm_status": "labelled", "llm_answer": ans, "papers_conflict": conflict,
                "llm_label": "inconclusive" if conflict else first["label"],
                "baseline_answer": aggregate([x["baseline_answer"] for x in used])[0],
                "quote": first.get("quote"), "quote_verified": first.get("quote_verified"),
                "evidence_pmid": first["pmid"],
                "pvalue_agreement": pvalue_agreement(ans, r)})
            out["llm_agrees_with_baseline"] = out["llm_answer"] == out["baseline_answer"]
        rows.append(out)

    trials = pd.DataFrame(rows)
    trials.to_parquet(args.out / "trial_results.parquet", index=False)
    trials.to_csv(args.out / "trial_results.csv", index=False)

    print("\n=== Summary ===")
    print("llm_status:\n" + trials["llm_status"].value_counts().to_string())
    lab = trials[trials["llm_status"] == "labelled"]
    if len(lab):
        print("\nllm_label (labelled trials):\n" + lab["llm_label"].value_counts().to_string())
        print(f"\nconflicting papers: {int(lab['papers_conflict'].sum())}")
        print(f"agrees with keyword baseline: {lab['llm_agrees_with_baseline'].mean():.2f}")
        print("p-value cross-check:\n" + lab["pvalue_agreement"].value_counts().to_string())
    bad = (paper_df[paper_df["answer"].isin(["error", "fetch_failed"])]
           if len(paper_df) else paper_df)
    if len(bad):
        print(f"\n{len(bad)} papers errored or could not be fetched; rerun to retry "
              f"them (see error column in paper_results.csv)")
    if args.gold:
        evaluate(paper_df, args.gold)
    print(f"\nSaved to {args.out}/ (trial_results.csv is the main output)")


if __name__ == "__main__":
    main()