"""
Fetch a PubMed paper, ask BioMedLM whether the trial met its primary endpoint,
and point to the sentence the answer leaned on.

Changes versus the first version (each can be switched off to compare):
  1. NARROWER QUESTION: "Did the trial meet its primary endpoint? yes / no / unclear"
     instead of a five-way label. Safety and administrative stops are then decided
     by simple text rules, not by the model.
  2. OUTCOME SENTENCES ONLY: RESULTS and CONCLUSIONS sections (or, for unstructured
     abstracts, sentences with outcome keywords + the last two). --all-sentences
     turns this off.
  3. CONTEXTUAL CALIBRATION: the model's built-in bias toward some answers is
     estimated on content-free inputs ("N/A", "") and divided out.
     --no-calibrate turns this off.

Evidence is still found by ablation: the sentence whose removal most lowers the
answer's probability, plus the sentence that supports it alone. It is copied from
the abstract, so it is always verbatim, but it shows what the model leaned on, not
proof of reasoning.

Needs pubmed_fetch.py and biomedlm_label.py in the same folder.

Usage:
    python pubmed_label.py --model /home/hussein/biomedlm_fp16      # demo, PMID 36099710
    python pubmed_label.py 12345678 --expected positive --model ...
    python pubmed_label.py 36099710 --stub                          # no model
    python pubmed_label.py 36099710 --no-calibrate --all-sentences  # old behaviour
    python pubmed_label.py 36099710 --text-file abstract.txt        # if NCBI blocked
"""
import argparse
import json
import re
import sys
import urllib.error
from pathlib import Path

import biomedlm_label as bl
import pubmed_fetch as pf

ENDPOINT_LABELS = ["yes", "no", "unclear"]

KNOWN = {
    "36099710": {
        "expected": "efficacy_failure",
        "note": "SAKK 19/18, rogaratinib in squamous NSCLC, closed for futility "
                "after stage 1 (NCT03762122)",
    },
}

# PLACEHOLDER examples, written by hand (deliberately not modelled on the test paper).
# Replace with ~10 real hand-labelled results passages from your own sample.
INSTRUCTION = ("Read the results of a clinical trial and decide whether the treatment "
               "met its primary endpoint or showed a clear benefit. "
               "Answer yes, no or unclear.\n\n")
EXAMPLES = [
    ("Median overall survival was 8.1 months with the drug versus 8.4 months with "
     "placebo (HR 0.98, p = 0.87). Grade 3 or worse adverse events occurred in 35% "
     "of patients.", "no"),
    ("The response rate was 45% versus 12% (p < 0.001), and median progression-free "
     "survival improved from 3.2 to 7.5 months.", "yes"),
    ("The study was terminated early after 9 patients were enrolled and no efficacy "
     "analysis was performed.", "unclear"),
    ("The primary endpoint was not met, with no significant difference between "
     "groups (p = 0.31).", "no"),
    ("Symptom scores fell significantly in the treatment arm compared with control "
     "(mean difference -2.4, p = 0.004).", "yes"),
]
FEW_SHOT = "".join(f"Results: {t}\nAnswer: {a}\n\n" for t, a in EXAMPLES)
TAIL = "Results: {text}\nAnswer:"
CONTENT_FREE = ["N/A", "", "Not available."]

SAFETY_STOP = re.compile(
    r"\b(trial|study)\s+(was|were)?\s*(terminated|stopped|halted|discontinued|suspended)"
    r"[^.]{0,100}(safety|toxicit|adverse|death)", re.I)
ADMIN_STOP = re.compile(
    r"\b(trial|study)\s+(was|were)?\s*(terminated|stopped|closed|halted|discontinued)"
    r"[^.]{0,100}(accrual|recruit|enrol|funding|sponsor|business)", re.I)

SECTION_RE = re.compile(r"^([A-Z][A-Za-z &/,\-]{2,40}):\s+")
OUTCOME_SECTIONS = ("RESULT", "FINDING", "CONCLUSION", "INTERPRETATION", "OUTCOME")
KEYWORDS = re.compile(
    r"\b(p\s*[<=>]|hazard|HR|response|survival|PFS|OS|significan\w*|endpoint|futil\w*|"
    r"fail\w*|did not|no difference|improv\w*|met|efficacy|terminat\w*|closed|stopped)\b",
    re.I)


# ----------------------------------------------------------------- sentences
def parse_sentences(abstract: str):
    """[(sentence, section_label_or_None)], keeping the label text in the sentence."""
    out, section = [], None
    for line in abstract.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = SECTION_RE.match(line)
        if m and m.group(1) == m.group(1).upper():
            section = m.group(1).upper()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line):
            if s.strip():
                out.append((s.strip(), section))
    return out


def select_outcome(parsed, all_sentences=False):
    if all_sentences:
        return [s for s, _ in parsed]
    if any(sec for _, sec in parsed):
        keep = [s for s, sec in parsed
                if sec and any(k in sec for k in OUTCOME_SECTIONS)]
    else:
        idx = {i for i, (s, _) in enumerate(parsed) if KEYWORDS.search(s)}
        idx |= set(range(max(0, len(parsed) - 2), len(parsed)))
        keep = [parsed[i][0] for i in sorted(idx)]
    return keep or [s for s, _ in parsed]


def join(title, sents):
    return (title.strip() + " " + " ".join(sents)).strip()


def fit_to_budget(title, sents, budget, count_tokens):
    kept = list(sents)
    while len(kept) > 1 and count_tokens(join(title, kept)) > budget:
        kept.pop(0)
    return kept


# ------------------------------------------------------------------- scoring
def make_prompt(text):
    return INSTRUCTION + FEW_SHOT + TAIL.format(text=text)


def raw_probs(scorer, text):
    return bl.to_probs(scorer.score(make_prompt(text), ENDPOINT_LABELS))


def calibration_prior(scorer):
    ps = [raw_probs(scorer, t) for t in CONTENT_FREE]
    return {l: sum(p[l] for p in ps) / len(ps) for l in ENDPOINT_LABELS}


def calibrate(p, prior):
    q = {l: p[l] / max(prior[l], 1e-6) for l in p}
    z = sum(q.values())
    return {l: v / z for l, v in q.items()}


def map_label(answer, abstract):
    if answer == "yes":
        return "positive"
    if answer == "unclear":
        return "inconclusive"
    if SAFETY_STOP.search(abstract):
        return "safety_failure"
    if ADMIN_STOP.search(abstract):
        return "administrative"
    return "efficacy_failure"


def find_evidence(prob_fn, title, sents, answer, p_full, abstract, top_k):
    rows = []
    for i, s in enumerate(sents):
        others = sents[:i] + sents[i + 1:]
        p_without = prob_fn(join(title, others))[answer]
        p_alone = prob_fn(s)[answer]
        rows.append({
            "sentence": s, "p_without": round(p_without, 3),
            "p_alone": round(p_alone, 3), "drop": round(p_full - p_without, 3),
            "score": round(0.5 * (p_full - p_without) + 0.5 * p_alone, 3),
            "char_start": abstract.find(s)})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return [r for r in rows if r["score"] > 0][:top_k]


def get_paper(args):
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
        return {"pmid": args.pmid, "title": args.title or "", "journal": "",
                "year": "", "abstract": text}
    try:
        xml = pf.fetch_xml([args.pmid], args.email, args.api_key)
    except urllib.error.HTTPError as e:
        sys.exit(f"NCBI returned an error: HTTP {e.code} {e.reason}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach NCBI: {e.reason}\n"
                 "Save the abstract to a file and use --text-file instead.")
    papers = pf.parse_articles(xml)
    if not papers or not papers[0]["abstract"]:
        sys.exit(f"No abstract found for PMID {args.pmid}.")
    return papers[0]


def show(title, p, best):
    print(title)
    for k, v in sorted(p.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<10}{v:6.3f}" + ("   <--" if k == best else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pmid", nargs="?", default="36099710")
    ap.add_argument("--expected", choices=bl.LABELS)
    ap.add_argument("--email")
    ap.add_argument("--api-key")
    ap.add_argument("--model", default="stanford-crfm/BioMedLM")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--text-file")
    ap.add_argument("--title", default="")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--all-sentences", action="store_true",
                    help="use the whole abstract, not just outcome sentences")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    known = KNOWN.get(args.pmid, {})
    expected = args.expected or known.get("expected")
    if known:
        print(f"Known case: {known['note']}")

    paper = get_paper(args)
    abstract = paper["abstract"]
    print(f"\nPMID {paper['pmid']} | {paper['journal']} | {paper['year']}\n{paper['title']}")

    scorer = bl.StubScorer() if args.stub else bl.HFScorer(args.model)
    budget = scorer.max_ctx - scorer.count_tokens(make_prompt("")) - 12
    parsed = parse_sentences(abstract)
    sents = fit_to_budget(paper["title"], select_outcome(parsed, args.all_sentences),
                          budget, scorer.count_tokens)
    print(f"\nSentences shown to the model: {len(sents)} of {len(parsed)} "
          f"({'all' if args.all_sentences else 'outcome sections only'})")

    prior = None if args.no_calibrate else calibration_prior(scorer)
    if prior:
        print("Model's built-in bias (content-free inputs): " +
              ", ".join(f"{k} {v:.2f}" for k, v in prior.items()))

    def prob_fn(text):
        p = raw_probs(scorer, text)
        return p if prior is None else calibrate(p, prior)

    text = join(paper["title"], sents)
    raw = raw_probs(scorer, text)
    final = prob_fn(text)
    answer = max(final, key=final.get)
    print()
    show("Raw answer probabilities:", raw, max(raw, key=raw.get))
    if prior:
        show("\nCalibrated answer probabilities:", final, answer)

    label = map_label(answer, abstract)
    print(f"\nQuestion: did the trial meet its primary endpoint?  Answer: {answer}")
    print(f"Mapped label: {label}"
          + ("  (rule: trial stopped for safety)" if label == "safety_failure" else "")
          + ("  (rule: trial stopped for administrative reasons)"
             if label == "administrative" else ""))

    top = find_evidence(prob_fn, paper["title"], sents, answer, final[answer],
                        abstract, args.top_k)
    print(f"\nEvidence the model leaned on for '{answer}':")
    verified = True
    for r in top:
        ok = r["sentence"] in abstract
        verified &= ok
        print(f"  [{r['score']:.3f}] (drop {r['drop']:+.3f}, alone {r['p_alone']:.3f}) "
              f"{'verbatim in abstract' if ok else 'NOT FOUND'}\n      \"{r['sentence']}\"")
    if not top:
        print("  (no sentence clearly drives the answer; treat as weak evidence)")

    passed = None
    if expected:
        passed = label == expected
        print(f"\nExpected: {expected}   Predicted: {label}   ->  "
              f"{'PASS' if passed else 'FAIL'}")

    record = {"pmid": paper["pmid"], "title": paper["title"], "answer": answer,
              "label": label, "raw_probs": {k: round(v, 3) for k, v in raw.items()},
              "calibrated_probs": {k: round(v, 3) for k, v in final.items()},
              "prior": prior, "expected": expected, "passed": passed,
              "evidence": top, "evidence_verbatim": verified,
              "settings": {"calibrate": not args.no_calibrate,
                           "all_sentences": args.all_sentences},
              "model": "stub" if args.stub else args.model}
    out = args.out_json or Path(f"pubmed_label_{paper['pmid']}.json")
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()