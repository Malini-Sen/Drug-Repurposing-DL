"""
Step 1: use BioMedLM to judge trials that have no primary-outcome p-value.

Selects trials from trials_clean that are review candidates but have no usable
p-value, builds a short text for each, and asks BioMedLM which label fits best.
BioMedLM is a base model (not instruction-tuned), so instead of asking it to write
JSON, we show it a few labelled examples and compare the likelihood of each label
word. The label probabilities are a rough signal, NOT calibrated confidence.

Usage:
    pip install pandas pyarrow torch transformers
    python biomedlm_label.py --in aact_out/trials_clean.parquet --out aact_out --limit 20
    python biomedlm_label.py --in aact_out/trials_clean.parquet --out aact_out --stub   # no model

Outputs (in --out):
    llm_labels_step1.parquet / .csv
"""
import argparse
import math
from pathlib import Path

import pandas as pd

LABELS = ["efficacy_failure", "safety_failure", "positive", "inconclusive",
          "administrative"]

# PLACEHOLDER examples written by hand for illustration. Replace them with 3-5 real,
# hand-labelled trials from your own review sample before trusting any results.
INSTRUCTION = (
    "Classify the outcome of a clinical trial. Labels: efficacy_failure, "
    "safety_failure, positive, inconclusive, administrative.\n\n"
)
FEW_SHOT = (
    "Trial: Drug A for condition X. Status: TERMINATED. Reason stopped: futility at "
    "interim analysis, no difference from control.\nLabel: efficacy_failure\n\n"
    "Trial: Drug B for condition Y. Status: TERMINATED. Reason stopped: sponsor "
    "decision and lack of funding.\nLabel: administrative\n\n"
    "Trial: Drug C for condition Z. Status: COMPLETED. Primary outcome was met and "
    "symptoms improved significantly versus placebo.\nLabel: positive\n\n"
    "Trial: Drug D for condition W. Status: TERMINATED. Reason stopped: serious "
    "adverse events in the treatment arm.\nLabel: safety_failure\n\n"
)
TAIL = "Trial: {trial}\nLabel:"


# ------------------------------------------------------------------ selection
def load_input(path: Path) -> pd.DataFrame:
    return (pd.read_parquet(path) if path.suffix == ".parquet"
            else pd.read_csv(path, low_memory=False))


def select_unscored(df: pd.DataFrame) -> pd.DataFrame:
    """Review candidates with no usable primary-outcome p-value."""
    m = df["review_candidate"].astype(str).str.lower().eq("true")
    if "min_primary_p" in df:
        m &= pd.to_numeric(df["min_primary_p"], errors="coerce").isna()
    else:
        print("[warn] no min_primary_p column; selecting all review candidates")
    return df[m].copy()


def primary_outcome_text(pq_dir):
    """nct_id -> short primary outcome title/description, if outcomes.parquet exists."""
    if pq_dir is None:
        return {}
    path = Path(pq_dir) / "outcomes.parquet"
    if not path.exists():
        return {}
    o = pd.read_parquet(path)
    if not {"nct_id", "outcome_type", "title"} <= set(o.columns):
        return {}
    o = o[o["outcome_type"].str.upper() == "PRIMARY"]
    desc = o["description"] if "description" in o else ""
    o = o.assign(txt=(o["title"].fillna("") + ". " + pd.Series(desc, index=o.index)
                      .fillna("").astype(str)).str.strip())
    return o.groupby("nct_id")["txt"].first().to_dict()


# ---------------------------------------------------------------- text builder
def cap(s, n):
    s = "" if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    return s[:n]


def build_trial_text(row, outcome_map, budget, count_tokens) -> str:
    head = (f"{cap(row.get('drugs_clean'), 200)} for {cap(row.get('conditions'), 150)}. "
            f"Status: {cap(row.get('overall_status'), 30)}.")
    why = cap(row.get("why_stopped"), 300)
    outc = cap(outcome_map.get(row["nct_id"], ""), 400)

    def fixed(w, o):
        t = head
        if w:
            t += f" Reason stopped: {w}."
        if o:
            t += f" Primary outcome: {o}."
        return t

    text = fixed(why, outc)
    if count_tokens(text) > budget:
        text = fixed(why[:150], outc[:150])
    remaining = budget - count_tokens(text)
    words = cap(row.get("brief_summary"), 3000).split()
    while words and count_tokens(" Summary: " + " ".join(words)) > remaining:
        words = words[: int(len(words) * 0.8)]
    if words and remaining > 20:
        text += " Summary: " + " ".join(words)
    return text


# --------------------------------------------------------------------- scorers
class StubScorer:
    """Keyword stand-in so the pipeline can be tested without the model."""
    max_ctx = 1024

    def count_tokens(self, s):
        return int(len(s.split()) * 1.4)

    def score(self, prompt, labels=None):
        if labels and set(labels) == {"yes", "no", "unclear"}:
            tail = prompt.rsplit("Results:", 1)[-1].lower().replace(
                "failed to improve", "failed")
            n = sum(k in tail for k in ["failed", "futil", "not met", "no significant",
                                         "did not", "no difference"])
            y = sum(k in tail for k in ["improv", "superior", "met its primary",
                                         "p<0.001", "p < 0.001"])
            return {"yes": 2.0 * y - 1.0, "no": 2.0 * n - 1.0,
                    "unclear": 0.5 if y == n else -1.0}
        tail = prompt.rsplit("Trial:", 1)[-1].lower()
        hits = {
            "efficacy_failure": ["futil", "lack of efficacy", "lack of response",
                                 "not effective", "no benefit"],
            "safety_failure": ["safety", "adverse", "toxic"],
            "positive": ["improved", "met the primary", "superior"],
            "administrative": ["fund", "sponsor", "accru", "enrol", "recruit",
                               "business", "decision"],
        }
        out = {}
        for lab in LABELS:
            n = sum(k in tail for k in hits.get(lab, []))
            out[lab] = -1.0 - 0.0 * n + (2.0 * n if n else 0.0) - (0 if n else 1.5)
        if not any(v > -1 for v in out.values()):
            out["inconclusive"] = 0.0
        return out


class HFScorer:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype).to(self.device).eval()
        cfg = self.model.config
        self.max_ctx = getattr(cfg, "n_positions", None) or \
            getattr(cfg, "max_position_embeddings", 1024)
        print(f"Loaded {model_name} on {self.device}, context {self.max_ctx} tokens")

    def count_tokens(self, s):
        return len(self.tok(s)["input_ids"])

    def score(self, prompt, labels=None):
        labels = labels or LABELS
        torch = self.torch
        p_ids = self.tok(prompt)["input_ids"]
        seqs, spans = [], []
        for lab in labels:
            l_ids = self.tok(" " + lab)["input_ids"]
            seqs.append(p_ids + l_ids)
            spans.append(len(l_ids))
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=self.device)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs],
                            device=self.device)
        with torch.no_grad():
            logp = torch.log_softmax(
                self.model(input_ids=ids, attention_mask=mask).logits.float(), -1)
        out = {}
        for i, lab in enumerate(labels):
            start, n = len(p_ids), spans[i]
            tgt = torch.tensor(seqs[i][start:], device=self.device)
            out[lab] = logp[i, start - 1:start - 1 + n].gather(1, tgt[:, None]).sum().item()
        return out


def to_probs(logps: dict) -> dict:
    m = max(logps.values())
    exps = {k: math.exp(v - m) for k, v in logps.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


def provisional_use(label, prob, min_prob):
    if label == "efficacy_failure" and prob >= min_prob:
        return "candidate_negative"
    if label == "efficacy_failure":
        return "weak_candidate_negative"
    if label == "safety_failure":
        return "safety_stream"
    if label == "positive":
        return "exclude_positive"
    return "not_negative"


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", default="aact_out", type=Path)
    ap.add_argument("--parquet-dir", type=Path, default=None,
                    help="AACT parquet folder (default: OUT/parquet if it exists)")
    ap.add_argument("--model", default="stanford-crfm/BioMedLM")
    ap.add_argument("--limit", type=int, default=None, help="only score the first N")
    ap.add_argument("--min-prob", type=float, default=0.5)
    ap.add_argument("--stub", action="store_true", help="keyword stand-in, no model")
    args = ap.parse_args()

    df = load_input(args.inp)
    sel = select_unscored(df)
    print(f"Trials in input: {len(df):,}   review candidates without p-value: {len(sel):,}")
    if args.limit:
        sel = sel.head(args.limit)

    pq = args.parquet_dir or (args.out / "parquet")
    outcome_map = primary_outcome_text(pq if Path(pq).exists() else None)
    print(f"Primary-outcome text available for {len(outcome_map):,} trials")

    scorer = StubScorer() if args.stub else HFScorer(args.model)
    base = INSTRUCTION + FEW_SHOT + TAIL.format(trial="")
    budget = scorer.max_ctx - scorer.count_tokens(base) - 12
    print(f"Token budget per trial text: {budget}")

    rows = []
    for i, (_, r) in enumerate(sel.iterrows(), 1):
        text = build_trial_text(r, outcome_map, budget, scorer.count_tokens)
        probs = to_probs(scorer.score(INSTRUCTION + FEW_SHOT + TAIL.format(trial=text)))
        label = max(probs, key=probs.get)
        rows.append({
            "nct_id": r["nct_id"], "drugs_clean": r.get("drugs_clean"),
            "conditions": r.get("conditions"), "overall_status": r.get("overall_status"),
            "why_stopped": r.get("why_stopped"), "llm_label": label,
            "llm_top_prob": round(probs[label], 3),
            **{f"p_{k}": round(v, 3) for k, v in probs.items()},
            "provisional_use": provisional_use(label, probs[label], args.min_prob),
            "text_used": text,
        })
        if i % 10 == 0:
            print(f"  scored {i}/{len(sel)}")

    out = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out / "llm_labels_step1.parquet", index=False)
    out.to_csv(args.out / "llm_labels_step1.csv", index=False)
    print("\nLabels:\n" + out["llm_label"].value_counts().to_string())
    print("\nProvisional use:\n" + out["provisional_use"].value_counts().to_string())
    print(f"\nSaved to {args.out}/ (llm_labels_step1.parquet and .csv)")


if __name__ == "__main__":
    main()