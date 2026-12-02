"""
Builds the knowledge graph from Open Targets tables (see download_ot.py).

    python "data_pipeline/download_ot.py"
    python "data_pipeline/build_kg.py"                              # writes Dataset_v2/
    python "data_pipeline/build_kg.py" --add phenotypes tissues     # writes Dataset_v3_pheno_tissue/

Output
    kg_full_nodes.parquet   node_id, node_type, name, idx, smiles, drug_type, vague
    kg_full_edges.parquet   src_id, src_type, relation, dst_id, dst_type, weight, ... , src_idx, dst_idx
    clinical_pairs.parquet  every drug-disease pair with any clinical record (never a random negative)
    combination_only_approvals.parquet   approved pairs seen only in multi-drug approval records
    salt_candidates.parquet drug pairs whose names differ only by a salt or ester word
    drug_features.parquet   node_id and the "on" bits of each drug's Morgan structure fingerprint
    meta.json               release, rules, datasources, excluded diagnostic agents, counts
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent

FINGERPRINT_BITS, FINGERPRINT_RADIUS = 1024, 2
MIN_GENE_SCORE = 0.2                 # disease-gene association score
MIN_PPI_SCORE = 0.7                  # gene-gene interaction score
# datasources whose evidence comes from drugs or their trials: using them would reveal drug-disease answers
EXCLUDED_DATASOURCES = ("chembl", "clinical", "drug", "cancer_biomarkers")
FAIL_WEIGHT = {"PHASE_4": -1.0, "PHASE_3": -1.0, "PHASE_2_3": -0.8, "PHASE_2": -0.4}
TRIAL_WEIGHT = {"PHASE_3": 0.3, "PHASE_2_3": 0.2, "PHASE_2": 0.05}  # load_kg.py may override these
STOP_RELATIONS = {  # relation -> (Open Targets stop category, label)
    "drug_failed_disease": ("Negative", "efficacy"),
    "drug_stopped_safety_disease": ("Safety_Sideeffects", "safety"),
}
STAGE_ORDER = ("APPROVAL", "PREAPPROVAL", "PHASE_4", "PHASE_3", "PHASE_2_3", "PHASE_2",
               "PHASE_1_2", "PHASE_1", "EARLY_PHASE_1", "IND", "PRECLINICAL", "UNKNOWN")
MIN_TISSUE_SPECIFICITY = 0.75        # --add tissues: GTEx gene-tissue specificity score
ADDITIONS = {"phenotypes": "pheno", "tissues": "tissue"}  # --add name -> part of the output folder name
VAGUE_MIN_DRUGS = 3                  # a subterm "qualifies" with this many approved drugs ...
VAGUE_MAX_SUBTERMS = 10              # ... and a disease with more qualifying subterms than this is very broad

# Imaging agents and diagnostic test substances, by molecule ID. A record is dropped if its own
# molecule or its parent is listed. Therapeutic forms (e.g. iobenguane I-131, sodium iodide I-131,
# gallium nitrate) are deliberately absent.
DIAGNOSTIC_IDS = {
    "CHEMBL4297336", "CHEMBL4297407",                                    # C-11 acetate, I-123 altropane
    "CHEMBL1200365",                                                     # aminohippurate
    "CHEMBL1201189", "CHEMBL1200727", "CHEMBL1200535",                   # N-13 ammonia, Rb-82, Tl-201
    "CHEMBL2108253", "CHEMBL2108285", "CHEMBL2108809", "CHEMBL1743091",  # imaging antibodies
    "CHEMBL2105897", "CHEMBL1201502", "CHEMBL2104979", "CHEMBL1796998",  # barium, ferumoxides, US contrast
    "CHEMBL2095207", "CHEMBL4297339",                                    # C-11 choline, Cu-64 dotatate
    "CHEMBL2103784", "CHEMBL6067494", "CHEMBL2108161", "CHEMBL1236821",  # cosyntropin, secretin, tuberculin, xylose
    "CHEMBL1200764", "CHEMBL3989695",                                    # methacholine challenge, regadenoson
    "CHEMBL1201220", "CHEMBL1200839", "CHEMBL1200581",                   # diatrizoate
    "CHEMBL1200507", "CHEMBL2107214", "CHEMBL1200932", "CHEMBL1200614", "CHEMBL1201291",  # iodinated contrast
    "CHEMBL1200571", "CHEMBL1200346", "CHEMBL1200431", "CHEMBL1200593", "CHEMBL1200457",
    "CHEMBL2103740",                                                     # gadolinium contrast
    "CHEMBL566752", "CHEMBL1774461", "CHEMBL3545253", "CHEMBL254468", "CHEMBL4594261",
    "CHEMBL2042122", "CHEMBL4297334",                                    # F-18 tracers
    "CHEMBL1200994", "CHEMBL1201785", "CHEMBL1646",                      # Ga-67 citrate, hexaminolevulinate, ICG
    "CHEMBL1615777", "CHEMBL3989901", "CHEMBL3989517",                   # I-123 iobenguane, iodofiltic, ioflupane
    "CHEMBL1200744", "CHEMBL1201083",                                    # F-18 fluoride, I-123 iodide
}
# every molecule whose name contains one of these is also a diagnostic agent
DIAGNOSTIC_NAME_PARTS = ("TECHNETIUM TC", "TILMANOCEPT", "FANOLESOMAB")
# parents of listed tracers that have no therapeutic use of their own
DIAGNOSTIC_PARENT_NAMES = (
    "FLORBETABEN", "FLORBETAPIR", "FLORTAUCIPIR", "FLUCICLOVINE", "FLUOROESTRADIOL", "FLUTEMETAMOL",
    "PIFLUFOLASTAT", "IOFLUPANE", "HEXAMINOLEVULINATE", "METHACHOLINE", "REGADENOSON ANHYDROUS",
    "DIATRIZOIC ACID", "GADOXETIC ACID", "AMINOHIPPURIC ACID", "INDOCYANINE GREEN ACID FORM", "ALTROPANE",
)
SALT_WORDS = set("""SODIUM DISODIUM POTASSIUM DIPOTASSIUM CALCIUM MAGNESIUM HYDROCHLORIDE DIHYDROCHLORIDE
HYDROBROMIDE SULFATE SULPHATE PHOSPHATE ACETATE CITRATE TARTRATE BITARTRATE MALEATE FUMARATE HEMIFUMARATE
SUCCINATE MESYLATE MESILATE TOSYLATE BESYLATE NITRATE CHLORIDE BROMIDE LACTATE GLUCONATE PROPIONATE
DIPROPIONATE VALERATE BUTYRATE BENZOATE PIVALATE PALMITATE STEARATE DECANOATE ENANTHATE CYPIONATE
MEDOXOMIL PIVOXIL AXETIL PROXETIL DISOPROXIL ETEXILATE MOFETIL LAUROXIL PAMOATE EMBONATE ANHYDROUS
MONOHYDRATE DIHYDRATE HYDRATE TROMETHAMINE MEGLUMINE OLAMINE ARGININE LYSINE""".split())


def _as_list(value) -> list:
    return [] if value is None else list(value)


class Tables:
    def __init__(self, folder: Path):
        self.folder = folder

    def read(self, name: str, columns, filters=None) -> pd.DataFrame:
        path = self.folder / name
        if not path.is_dir():
            raise SystemExit(f"{path} is missing: run download_ot.py first")
        return pq.read_table(path, columns=columns, filters=filters).to_pandas()


def disease_gene_edges(tables: Tables, genes: set, log: dict) -> pd.DataFrame:
    """Best score per (disease, gene) over the datasources that are not drug-derived."""
    parts, seen = [], Counter()
    for file in sorted((tables.folder / "association_by_datasource_direct").glob("*.parquet")):
        frame = pq.read_table(file, columns=["diseaseId", "targetId", "aggregationType", "aggregationValue",
                                             "associationScore"]).to_pandas()
        kinds = set(frame["aggregationType"].unique())
        if kinds != {"datasourceId"}:
            raise SystemExit(f"unexpected aggregationType values: {kinds}")
        seen.update(frame["aggregationValue"].value_counts().to_dict())
        drop = frame["aggregationValue"].str.contains("|".join(EXCLUDED_DATASOURCES), case=False)
        frame = frame[~drop & (frame["associationScore"] >= MIN_GENE_SCORE) & frame["targetId"].isin(genes)]
        parts.append(frame.groupby(["diseaseId", "targetId"], as_index=False)["associationScore"].max())
    edges = pd.concat(parts).groupby(["diseaseId", "targetId"], as_index=False)["associationScore"].max()
    dropped = sorted(n for n in seen if any(p in n.lower() for p in EXCLUDED_DATASOURCES))
    log["datasources_kept"] = sorted(set(seen) - set(dropped))
    log["datasources_dropped"] = dropped
    if not dropped:
        raise SystemExit("no drug-derived datasource was found to exclude: check the datasource names")
    print("datasources kept   :", log["datasources_kept"])
    print("datasources DROPPED:", dropped)
    return edges.rename(columns={"diseaseId": "src_id", "targetId": "dst_id", "associationScore": "weight"})


def fingerprints(ids, smiles: dict) -> pd.DataFrame:
    """Morgan fingerprint of every drug that has a readable structure."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:
        raise SystemExit("rdkit is needed to build drug fingerprints: pip install rdkit")
    RDLogger.DisableLog("rdApp.*")  # unreadable structures are counted instead
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS)
    rows, unreadable = [], 0
    for drug in ids:
        text = smiles.get(drug)
        if not isinstance(text, str) or not text:
            continue
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            unreadable += 1
            continue
        rows.append({"node_id": drug, "bits": list(generator.GetFingerprint(molecule).GetOnBits())})
    print(f"drug fingerprints: {len(rows):,} of {len(ids):,} drugs ({unreadable} unreadable structures)")
    return pd.DataFrame(rows)


def phenotype_edges(tables: Tables, disease_nodes: set) -> pd.DataFrame:
    """disease -> phenotype (an HPO or disease term), for diseases that are already nodes."""
    frame = tables.read("disease_phenotype", ["disease", "phenotype", "evidence"])
    shown = frame["evidence"].map(lambda items: any(  # "P" = phenotypic abnormality, and not negated
        x is not None and x.get("aspect") == "P" and not x.get("qualifierNot") for x in _as_list(items)))
    frame = frame[shown & frame["disease"].isin(disease_nodes) & (frame["disease"] != frame["phenotype"])]
    frame = frame.dropna(subset=["phenotype"]).drop_duplicates(["disease", "phenotype"])
    return (frame.rename(columns={"disease": "src_id", "phenotype": "dst_id"})[["src_id", "dst_id"]]
            .sort_values(["src_id", "dst_id"]).assign(weight=1.0))


def tissue_edges(tables: Tables, genes: set):
    """gene -> tissue for genes that are specific to a tissue in GTEx. -> (edges, tissue names)"""
    frame = tables.read("baseline_expression",
                        ["targetId", "tissueBiosampleId", "tissueBiosampleFromSource", "specificity_score"],
                        filters=[("datasourceId", "=", "gtex"), ("specificity_score", ">=", MIN_TISSUE_SPECIFICITY)])
    frame = frame.dropna(subset=["targetId", "tissueBiosampleId"])
    frame = frame[frame["targetId"].isin(genes)]
    if len(frame) == 0:
        raise SystemExit("no GTEx rows found in baseline_expression")
    names = dict(zip(frame["tissueBiosampleId"], frame["tissueBiosampleFromSource"]))
    edges = (frame.groupby(["targetId", "tissueBiosampleId"], as_index=False)["specificity_score"].max()
             .rename(columns={"targetId": "src_id", "tissueBiosampleId": "dst_id", "specificity_score": "weight"}))
    return edges, names


def build(release: str, out: Path, add=()):
    tables = Tables(HERE / "raw" / release)
    log: dict = {"release": release}
    molecules = tables.read("drug_molecule", ["id", "name", "parentId", "drugType", "canonicalSmiles"])
    diseases = tables.read("disease", ["id", "name", "parents", "ancestors"])
    targets = tables.read("target", ["id", "approvedSymbol", "pathways", "targetClass"])
    genes = set(targets["id"])

    # ---------------------------------------------------------------- drug ids
    mol_ids = set(molecules["id"])
    # salts and other child forms are merged into their parent, when the parent exists in the table
    parent = {i: (p if isinstance(p, str) and p in mol_ids else i)
              for i, p in zip(molecules["id"], molecules["parentId"])}
    drug_name = {i: n for i, n in zip(molecules["id"], molecules["name"])}
    upper = {i: str(n).upper() for i, n in drug_name.items()}
    diagnostic = set(DIAGNOSTIC_IDS)
    diagnostic |= {i for i, n in upper.items() if any(part in n for part in DIAGNOSTIC_NAME_PARTS)}
    diagnostic |= {i for i, n in upper.items() if n in DIAGNOSTIC_PARENT_NAMES}

    def to_parent(drug_id):
        return parent.get(drug_id, drug_id)

    def is_diagnostic(drug_id):
        return drug_id in diagnostic or to_parent(drug_id) in diagnostic

    # ---------------------------------------------------------------- clinical indications
    indication = tables.read("clinical_indication", ["drugId", "diseaseId", "maxClinicalStage"])
    indication = indication.dropna(subset=["drugId", "diseaseId"]).copy()
    unknown_stage = set(indication["maxClinicalStage"]) - set(STAGE_ORDER)
    if unknown_stage:
        raise SystemExit(f"unknown clinical stages: {unknown_stage}")
    indication["drug"] = indication["drugId"].map(to_parent)
    clinical = set(zip(indication["drug"], indication["diseaseId"]))
    usable = indication[~indication["drugId"].map(is_diagnostic)]
    usable = usable.assign(rank=usable["maxClinicalStage"].map({s: i for i, s in enumerate(STAGE_ORDER)}))
    best = usable.sort_values("rank", kind="stable").drop_duplicates(["drug", "diseaseId"])
    stage_of = dict(zip(zip(best["drug"], best["diseaseId"]), best["maxClinicalStage"]))
    approved = {pair for pair, stage in stage_of.items() if stage == "APPROVAL"}
    every_approval = set(zip(indication.loc[indication.maxClinicalStage == "APPROVAL", "drug"],
                             indication.loc[indication.maxClinicalStage == "APPROVAL", "diseaseId"]))
    log["approved_pairs_dropped_as_diagnostic"] = len(every_approval - approved)

    # ---------------------------------------------------------------- clinical reports
    reports = tables.read("clinical_report", [
        "id", "origin", "type", "clinicalStage", "trialOverallStatus", "trialWhyStopped",
        "trialStopReasonCategories", "qualityControls", "drugs", "diseases", "trialStartDate"])
    approval_drug_counts: dict = {}
    stops = {relation: [] for relation in STOP_RELATIONS}
    for r in reports.itertuples(index=False):
        drugs = [x["drugId"] for x in _as_list(r.drugs) if x is not None and x.get("drugId")]
        found = [x["diseaseId"] for x in _as_list(r.diseases) if x is not None and x.get("diseaseId")]
        for drug in drugs:
            for disease in found:
                pair = (to_parent(drug), disease)
                clinical.add(pair)
                if r.clinicalStage == "APPROVAL" and r.type == "INDICATION":
                    approval_drug_counts.setdefault(pair, []).append(len(_as_list(r.drugs)))
        # a failure counts only for a clean, terminated trial of one drug in one disease
        if (r.origin != "CLINICAL_TRIAL" or r.trialOverallStatus != "TERMINATED"
                or len(_as_list(r.drugs)) != 1 or len(_as_list(r.diseases)) != 1
                or not drugs or not found or len(_as_list(r.qualityControls))
                or r.clinicalStage not in FAIL_WEIGHT or is_diagnostic(drugs[0])):
            continue
        categories = _as_list(r.trialStopReasonCategories)
        for relation, (category, _) in STOP_RELATIONS.items():
            if category in categories:
                stops[relation].append({
                    "src_id": to_parent(drugs[0]), "dst_id": found[0], "weight": FAIL_WEIGHT[r.clinicalStage],
                    "stage": r.clinicalStage, "trial_id": str(r.id).upper(), "date": r.trialStartDate,
                    "why": r.trialWhyStopped, "categories": categories})

    edge_tables = {}
    edge_tables["drug_treats_disease"] = pd.DataFrame(sorted(approved), columns=["src_id", "dst_id"]).assign(
        weight=1.0, stage="APPROVAL")
    for relation, (_, label) in STOP_RELATIONS.items():
        rows = [row for row in stops[relation] if (row["src_id"], row["dst_id"]) not in approved]
        grouped = []
        for (src, dst), group in pd.DataFrame(rows).groupby(["src_id", "dst_id"]):
            worst = group.loc[group["weight"].idxmin()]
            dates = group["date"].dropna()
            grouped.append({
                "src_id": src, "dst_id": dst, "weight": worst["weight"], "stage": worst["stage"],
                "stop_category": label, "stop_categories": sorted({c for cs in group["categories"] for c in cs}),
                "trial_ids": sorted(set(group["trial_id"])),
                "trial_start_date": str(dates.max()) if len(dates) else None,
                "why_stopped": " | ".join(sorted({w for w in group["why"] if isinstance(w, str)}))})
        edge_tables[relation] = pd.DataFrame(grouped)

    stopped = set()
    for relation in STOP_RELATIONS:
        stopped |= set(zip(edge_tables[relation]["src_id"], edge_tables[relation]["dst_id"]))
    trials = sorted((drug, disease, stage) for (drug, disease), stage in stage_of.items()
                    if stage in TRIAL_WEIGHT and (drug, disease) not in stopped)
    edge_tables["drug_in_trials_disease"] = pd.DataFrame(trials, columns=["src_id", "dst_id", "stage"])
    edge_tables["drug_in_trials_disease"]["weight"] = edge_tables["drug_in_trials_disease"]["stage"].map(TRIAL_WEIGHT)

    # ---------------------------------------------------------------- drug -> gene
    moa = tables.read("drug_mechanism_of_action", ["chemblIds", "targets", "actionType"])
    moa = moa.explode("chemblIds").explode("targets").dropna(subset=["chemblIds", "targets"])
    moa = moa.assign(src_id=moa["chemblIds"].map(to_parent), dst_id=moa["targets"])
    moa = moa[moa["dst_id"].isin(genes) & ~moa["chemblIds"].map(is_diagnostic)]
    edge_tables["drug_targets_gene"] = (
        moa.groupby(["src_id", "dst_id"], as_index=False)["actionType"]
        .agg(lambda a: " | ".join(sorted({x for x in a if isinstance(x, str)})))
        .rename(columns={"actionType": "action_type"}).assign(weight=1.0))

    # ---------------------------------------------------------------- biology
    edge_tables["disease_associated_gene"] = disease_gene_edges(tables, genes, log)
    ppi = tables.read("interaction", ["targetA", "targetB", "scoring"], filters=[("scoring", ">=", MIN_PPI_SCORE)])
    ppi = ppi.dropna(subset=["targetA", "targetB"])
    ppi = ppi[ppi["targetA"].isin(genes) & ppi["targetB"].isin(genes)]
    edge_tables["gene_interacts_gene"] = (
        ppi.groupby(["targetA", "targetB"], as_index=False)["scoring"].max()
        .rename(columns={"targetA": "src_id", "targetB": "dst_id", "scoring": "weight"}))
    pathway_name, membership = {}, set()
    for gene, pathways in zip(targets["id"], targets["pathways"]):
        for p in _as_list(pathways):
            if p is not None and p.get("pathwayId"):
                pathway_name[p["pathwayId"]] = p.get("pathway")
                membership.add((gene, p["pathwayId"]))
    edge_tables["gene_in_pathway"] = pd.DataFrame(sorted(membership), columns=["src_id", "dst_id"]).assign(weight=1.0)

    # ---------------------------------------------------------------- disease nodes and hierarchy
    disease_name = dict(zip(diseases["id"], diseases["name"]))
    ancestors = {i: set(_as_list(a)) for i, a in zip(diseases["id"], diseases["ancestors"])}
    used = {d for _, d in clinical} | set(edge_tables["disease_associated_gene"]["src_id"])
    for relation in ("drug_treats_disease", "drug_in_trials_disease", *STOP_RELATIONS):
        used |= set(edge_tables[relation]["dst_id"])
    disease_nodes = used | {a for d in used for a in ancestors.get(d, ()) if a in disease_name}
    hierarchy = {(i, p) for i, parents in zip(diseases["id"], diseases["parents"]) if i in disease_nodes
                 for p in _as_list(parents) if p in disease_nodes and p != i}
    edge_tables["disease_subclass_of"] = pd.DataFrame(sorted(hierarchy), columns=["src_id", "dst_id"]).assign(weight=1.0)

    # ---------------------------------------------------------------- additions (--add)
    term_name, new_terms = {}, set()
    if "phenotypes" in add:
        edge_tables["disease_has_phenotype"] = phenotype_edges(tables, disease_nodes)
        terms = tables.read("disease_hpo", ["id", "name"])
        term_name = dict(zip(terms["id"], terms["name"]))
        new_terms = set(edge_tables["disease_has_phenotype"]["dst_id"]) - disease_nodes
        disease_nodes = disease_nodes | new_terms  # terms that are already disease nodes are reused

    # ---------------------------------------------------------------- nodes
    drug_nodes = {d for d, _ in clinical}
    for relation in ("drug_treats_disease", "drug_in_trials_disease", "drug_targets_gene", *STOP_RELATIONS):
        drug_nodes |= set(edge_tables[relation]["src_id"])
    gene_nodes = (set(edge_tables["drug_targets_gene"]["dst_id"])
                  | set(edge_tables["disease_associated_gene"]["dst_id"])
                  | set(edge_tables["gene_interacts_gene"]["src_id"])
                  | set(edge_tables["gene_interacts_gene"]["dst_id"])
                  | set(edge_tables["gene_in_pathway"]["src_id"]))

    tissue_name = {}
    if "tissues" in add:
        edge_tables["gene_expressed_in_tissue"], tissue_name = tissue_edges(tables, gene_nodes)
    disease_label = {**term_name, **disease_name, **{t: disease_name.get(t) or term_name.get(t) for t in new_terms}}

    approved_count = Counter(d for _, d in approved)
    subterms = Counter(a for d, n in approved_count.items() if n >= VAGUE_MIN_DRUGS for a in ancestors.get(d, ()))

    def vague(d):
        return (d in new_terms or d.startswith("HP_") or "measurement" in str(disease_name.get(d, "")).lower()
                or subterms[d] > VAGUE_MAX_SUBTERMS)

    smiles = dict(zip(molecules["id"], molecules["canonicalSmiles"]))
    drug_type = dict(zip(molecules["id"], molecules["drugType"]))
    symbol = dict(zip(targets["id"], targets["approvedSymbol"]))
    frames = []
    kinds = [("drug", drug_nodes, drug_name), ("disease", disease_nodes, disease_label),
             ("gene", gene_nodes, symbol), ("pathway", set(pathway_name), pathway_name)]
    if tissue_name:
        kinds.append(("tissue", set(tissue_name), tissue_name))
    for node_type, ids, names in kinds:
        ids = sorted(ids)
        frames.append(pd.DataFrame({
            "node_id": ids, "node_type": node_type, "name": [names.get(i) for i in ids], "idx": range(len(ids)),
            "smiles": [smiles.get(i) if node_type == "drug" else None for i in ids],
            "drug_type": [drug_type.get(i) if node_type == "drug" else None for i in ids],
            "vague": [vague(i) if node_type == "disease" else False for i in ids]}))
    nodes = pd.concat(frames, ignore_index=True)
    if not nodes["node_id"].is_unique:
        raise SystemExit("a node id is used by more than one node type")

    # ---------------------------------------------------------------- edges
    ends = {"drug_treats_disease": ("drug", "disease"), "drug_failed_disease": ("drug", "disease"),
            "drug_stopped_safety_disease": ("drug", "disease"), "drug_in_trials_disease": ("drug", "disease"),
            "drug_targets_gene": ("drug", "gene"), "disease_associated_gene": ("disease", "gene"),
            "disease_subclass_of": ("disease", "disease"), "gene_interacts_gene": ("gene", "gene"),
            "gene_in_pathway": ("gene", "pathway"), "disease_has_phenotype": ("disease", "disease"),
            "gene_expressed_in_tissue": ("gene", "tissue")}
    position = dict(zip(nodes["node_id"], nodes["idx"]))
    node_kind = dict(zip(nodes["node_id"], nodes["node_type"]))
    edges = []
    for relation, (src_type, dst_type) in ends.items():
        if relation not in edge_tables:
            continue
        table = edge_tables[relation]
        for side, expected in (("src_id", src_type), ("dst_id", dst_type)):
            bad = table[side].map(node_kind) != expected
            if bad.any():
                raise SystemExit(f"{relation}: {side} without a {expected} node: {list(table[side][bad][:5])}")
        edges.append(table.assign(src_type=src_type, relation=relation, dst_type=dst_type,
                                  source=f"open_targets_{release}",
                                  src_idx=table["src_id"].map(position), dst_idx=table["dst_id"].map(position)))
    edges = pd.concat(edges, ignore_index=True)
    columns = ["src_id", "src_type", "relation", "dst_id", "dst_type", "weight", "stage", "stop_category",
               "stop_categories", "trial_ids", "trial_start_date", "why_stopped", "action_type", "source",
               "src_idx", "dst_idx"]
    edges = edges[columns]

    # ---------------------------------------------------------------- extra files
    clinical_table = pd.DataFrame(sorted(clinical), columns=["drug_id", "disease_id"])
    combination = sorted(pair for pair, counts in approval_drug_counts.items()
                         if pair in approved and min(counts) > 1)
    by_name = {upper[i]: i for i in drug_nodes if i in upper}
    salts = []
    for name, drug in by_name.items():
        words = name.split()
        for cut in range(1, len(words)):
            base = " ".join(words[:cut])
            if base in by_name and all(w in SALT_WORDS for w in words[cut:]):
                salts.append((by_name[base], drug, base, name))
    salts = pd.DataFrame(sorted(salts), columns=["drug_a", "drug_b", "name_a", "name_b"])

    # ---------------------------------------------------------------- checks
    treats = set(zip(edge_tables["drug_treats_disease"]["src_id"], edge_tables["drug_treats_disease"]["dst_id"]))
    assert treats == approved
    assert not (stopped & approved), "a pair is both approved and failed"
    assert not ({(drug, disease) for drug, disease, _ in trials} & (approved | stopped))
    assert treats <= clinical

    out.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(out / "kg_full_nodes.parquet", index=False)
    edges.to_parquet(out / "kg_full_edges.parquet", index=False)
    clinical_table.to_parquet(out / "clinical_pairs.parquet", index=False)
    pd.DataFrame(combination, columns=["drug_id", "disease_id"]).to_parquet(
        out / "combination_only_approvals.parquet", index=False)
    salts.to_parquet(out / "salt_candidates.parquet", index=False)
    features = fingerprints(sorted(drug_nodes), smiles)
    features.to_parquet(out / "drug_features.parquet", index=False)
    log.update({
        "min_gene_score": MIN_GENE_SCORE, "min_ppi_score": MIN_PPI_SCORE, "additions": sorted(add),
        "min_tissue_specificity": MIN_TISSUE_SPECIFICITY if "tissues" in add else None,
        "failure_stage_weights": FAIL_WEIGHT, "trial_stage_weights": TRIAL_WEIGHT,
        "vague_rule": f"HP_ term, 'measurement' in name, or more than {VAGUE_MAX_SUBTERMS} subterms with "
                      f">= {VAGUE_MIN_DRUGS} approved drugs",
        "diagnostic_agents_excluded": {i: drug_name.get(i) for i in sorted(diagnostic)},
        "nodes": nodes["node_type"].value_counts().to_dict(),
        "edges": edges["relation"].value_counts().to_dict(),
        "clinical_pairs": len(clinical_table), "combination_only_approvals": len(combination),
        "salt_candidates": len(salts),
        "drug_fingerprint": {"type": "Morgan", "bits": FINGERPRINT_BITS, "radius": FINGERPRINT_RADIUS,
                             "drugs": len(features)},
    })
    (out / "meta.json").write_text(json.dumps(log, indent=2, default=str))
    for key in ("nodes", "edges"):
        print(f"\n{key}:", json.dumps(log[key], indent=2))
    print(f"\nclinical pairs {len(clinical_table):,} | combination-only approvals {len(combination):,} | "
          f"salt candidates {len(salts):,} | approved pairs dropped as diagnostic "
          f"{log['approved_pairs_dropped_as_diagnostic']}\nwritten to {out}")


def main():
    parser = argparse.ArgumentParser(description="Build the knowledge graph from Open Targets tables.")
    parser.add_argument("--release", default="26.09")
    parser.add_argument("--add", nargs="+", choices=list(ADDITIONS), default=[], help="extra relations")
    parser.add_argument("--out", default=None, help="default: Dataset_v2, or Dataset_v3_... with --add")
    args = parser.parse_args()
    parts = [short for name, short in ADDITIONS.items() if name in args.add]
    folder = "Dataset_v3_" + "_".join(parts) if parts else "Dataset_v2"
    build(args.release, Path(args.out or HERE.parent / "data" / folder), tuple(args.add))


if __name__ == "__main__":
    main()
