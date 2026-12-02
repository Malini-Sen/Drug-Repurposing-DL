"""
Describes a built knowledge graph: node and edge types, a picture of the schema and a
picture of a small real part of the graph.

    python "data_pipeline/describe_graph.py"       # reads Dataset_v2/, writes graph_overview/
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

PROJECT = Path(__file__).resolve().parent.parent
INK, MUTED, FAINT = "#191919", "#666666", "#c2c2c2"
NODE_COLOR = {"drug": "#257de0", "disease": "#f47230", "gene": "#00b894", "pathway": "#f2a600",
              "tissue": "#ee7fac"}
NODE_TEXT = {
    "drug": "A medicine or tested molecule (salts merged into the parent where Open Targets links them)",
    "disease": "A disease, symptom, phenotype or trait term",
    "gene": "A human gene; it also stands for the protein it makes",
    "pathway": "A Reactome biological pathway",
    "tissue": "A human tissue (GTEx)",
}
# relation: (from, to, meaning, weight, source table, use in training, line style)
RELATIONS = {
    "drug_treats_disease": ("drug", "disease", "Approved treatment", "1", "clinical_indication",
                            "Training edge and positive example; some hidden for validation and test",
                            dict(color="#006c10", lw=2.4, ls="-")),
    "drug_failed_disease": ("drug", "disease", "Trial stopped for lack of efficacy", "-1.0, -0.8, -0.4 by phase",
                            "clinical_report",
                            "Training edge and negative example; some hidden for validation and test",
                            dict(color="#dc3c3d", lw=2.2, ls=(0, (4, 2)))),
    "drug_in_trials_disease": ("drug", "disease", "In phase 2 or 3 trials, not approved",
                               "0.3 / 0.2 / 0.05 for phase 3 / 2-3 / 2", "clinical_indication",
                               "Set by `TRIAL_PAIRS`: graph edge only (default), unused, or also a weak positive; "
                               "never tested",
                               dict(color=MUTED, lw=1.8, ls=(0, (1, 1.6)))),
    "drug_stopped_safety_disease": ("drug", "disease", "Trial stopped for safety", "-1.0, -0.8, -0.4 by phase",
                                    "clinical_report", "**Skipped** by the loader",
                                    dict(color=FAINT, lw=1.6, ls=(0, (6, 3)))),
    "drug_targets_gene": ("drug", "gene", "Mechanism of action: the drug acts on this gene's product", "1",
                          "drug_mechanism_of_action", "Graph edge", dict(color=INK, lw=1.3, ls="-")),
    "disease_associated_gene": ("disease", "gene", "Evidence links the gene to the disease (no drug evidence)",
                                "association score, 0.2 to 1", "association_by_datasource_direct", "Graph edge",
                                dict(color=FAINT, lw=1.1, ls="-")),
    "disease_subclass_of": ("disease", "disease", "Narrower disease to broader disease", "1", "disease",
                            "Graph edge; also used to block related pairs",
                            dict(color=MUTED, lw=1.3, ls=(0, (7, 2, 1, 2)))),
    "gene_interacts_gene": ("gene", "gene", "The two proteins interact", "interaction score, 0.7 to 1",
                            "interaction", "Graph edge, both directions", dict(color="#00846a", lw=1.2, ls="-")),
    "gene_in_pathway": ("gene", "pathway", "The gene belongs to the pathway", "1", "target", "Graph edge",
                        dict(color="#b07a00", lw=0.9, ls="-")),
    "disease_has_phenotype": ("disease", "disease", "The disease shows this phenotype (a symptom or sign)", "1",
                              "disease_phenotype", "Graph edge", dict(color="#c4521a", lw=1.2, ls=(0, (3, 1.5)))),
    "gene_expressed_in_tissue": ("gene", "tissue", "The gene is specifically expressed in the tissue",
                                 "specificity score, 0.75 to 1", "baseline_expression", "Graph edge",
                                 dict(color="#b04a73", lw=1.1, ls="-")),
}


def draw_schema(node_count, edge_count, path):
    position = {"drug": (0.0, 0.0), "disease": (10.0, 0.0), "gene": (5.0, -4.4), "pathway": (5.0, -8.0)}
    if node_count.get("tissue"):
        position.update(pathway=(2.6, -8.0), tissue=(7.4, -8.0))
    figure, axis = plt.subplots(figsize=(12, 10.2))

    def arrow(start, end, bend, style, shrink=34):
        axis.add_patch(FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>",
                                       mutation_scale=15, shrinkA=shrink, shrinkB=shrink, zorder=1, **style))

    def label(x, y, relation, **kwargs):
        unused = " (not used)" if relation == "drug_stopped_safety_disease" else ""
        axis.text(x, y, f"{relation}\n{edge_count.get(relation, 0):,}{unused}", ha="center", va="center", fontsize=9.5,
                  color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=3, **kwargs)

    def style_of(relation):
        s = dict(RELATIONS[relation][6])
        s["linestyle"], s["linewidth"] = s.pop("ls"), s.pop("lw")
        return s

    # drug -> disease: four relations as separate arcs
    for relation, bend in (("drug_treats_disease", -0.46), ("drug_failed_disease", -0.22),
                           ("drug_in_trials_disease", 0.02), ("drug_stopped_safety_disease", 0.22)):
        start, end = position["drug"], position["disease"]
        arrow(start, end, bend, style_of(relation))
        label(5.0, -bend * 5.0, relation)  # an arc3 curve peaks at half of rad * length
    arrow(position["drug"], position["gene"], 0.08, style_of("drug_targets_gene"))
    label(1.7, -2.6, "drug_targets_gene")
    arrow(position["disease"], position["gene"], -0.08, style_of("disease_associated_gene"))
    label(8.3, -2.6, "disease_associated_gene")
    arrow(position["gene"], position["pathway"], 0.0, style_of("gene_in_pathway"))
    label((5.0 + position["pathway"][0]) / 2 - (0.4 if "tissue" in position else 0), -6.25, "gene_in_pathway")
    if "tissue" in position:
        arrow(position["gene"], position["tissue"], 0.0, style_of("gene_expressed_in_tissue"))
        label(6.9, -6.25, "gene_expressed_in_tissue")
    # relations from a node type to itself
    x, y = position["disease"]
    arrow((x + 0.25, y + 0.35), (x + 0.25, y - 0.35), -2.4, style_of("disease_subclass_of"), shrink=8)
    label(x + 1.9, y - 0.95, "disease_subclass_of")
    if edge_count.get("disease_has_phenotype"):
        arrow((x + 0.35, y + 0.2), (x - 0.15, y + 0.4), 2.6, style_of("disease_has_phenotype"), shrink=8)
        label(x + 1.75, y + 1.35, "disease_has_phenotype")
    x, y = position["gene"]
    arrow((x - 0.35, y + 0.2), (x - 0.35, y - 0.35), 2.4, style_of("gene_interacts_gene"), shrink=8)
    label(x - 2.5, y - 0.75, "gene_interacts_gene")

    for node, (x, y) in position.items():
        axis.scatter([x], [y], s=3600, color=NODE_COLOR[node], zorder=2, edgecolor="white", linewidth=2)
        offset = {"drug": (-0.75, 0, "right"), "disease": (0.0, -1.0, "center") if "disease_has_phenotype"
                  in edge_count else (0.0, 0.95, "center"), "gene": (1.0, -0.15, "left"),
                  "pathway": (1.0, 0, "left") if "tissue" not in position else (-0.9, 0, "right"),
                  "tissue": (0.9, 0, "left")}[node]
        axis.text(x + offset[0], y + offset[1], f"{node}\n{node_count.get(node, 0):,} nodes", ha=offset[2],
                  va="center", fontsize=13, color=INK, fontweight="bold", zorder=3)
    axis.set_title("Knowledge graph schema: node types and edge types (number of edges in the file)",
                   fontsize=13, color=INK, loc="left")
    axis.set_xlim(-2.6, 13.6)
    axis.set_ylim(-9.0, 3.2)
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def pick_example(edges, name, kind, disease_name):
    """A small, readable neighbourhood of one disease, chosen from the real edges."""
    ids = [i for i, n in name.items() if n == disease_name and kind[i] == "disease"]
    if not ids:
        raise SystemExit(f"no disease called {disease_name!r}")
    disease = ids[0]
    rel = {r: g for r, g in edges.groupby("relation")}
    targets = {d: list(g.dst_id) for d, g in rel["drug_targets_gene"].groupby("src_id")}
    associated = rel["disease_associated_gene"]
    associated = associated[associated.src_id == disease].set_index("dst_id").weight

    def drugs(relation, count, with_target=True):
        found = rel[relation][rel[relation].dst_id == disease]
        found = found[found.src_id.map(lambda d: bool(targets.get(d)) == with_target)]
        # prefer drugs whose targets are linked to the disease, then the stronger edge
        order = sorted(found.itertuples(), key=lambda e: (
            -max([associated.get(g, 0) for g in targets.get(e.src_id, [])] or [0]), -abs(e.weight), name[e.src_id]))
        return [e.src_id for e in order[:count]]

    chosen = {"drug_treats_disease": drugs("drug_treats_disease", 3) + drugs("drug_treats_disease", 1, False),
              "drug_failed_disease": drugs("drug_failed_disease", 1) or drugs("drug_failed_disease", 1, False),
              "drug_in_trials_disease": drugs("drug_in_trials_disease", 2)}
    shown_drugs = [d for group in chosen.values() for d in group]
    genes = []
    for drug in shown_drugs:  # up to two targets per drug, disease-linked ones first
        genes += sorted(targets.get(drug, []), key=lambda g: -associated.get(g, 0))[:2]
    genes = list(dict.fromkeys(genes))[:7]
    genes += [g for g in associated.sort_values(ascending=False).index if g not in genes][:9 - len(genes)]
    member = rel["gene_in_pathway"]
    member = member[member.src_id.isin(genes)]
    pathways = list(member.dst_id.value_counts().sort_index().sort_values(ascending=False, kind="stable").index[:4])
    hierarchy = rel["disease_subclass_of"]
    parents = sorted(hierarchy.dst_id[hierarchy.src_id == disease], key=lambda d: name[d])[:2]
    phenotypes, tissues = [], []
    if "disease_has_phenotype" in rel:
        found = rel["disease_has_phenotype"]
        phenotypes = sorted(set(found.dst_id[found.src_id == disease]) - set(parents), key=lambda d: name[d])[:3]
    if "gene_expressed_in_tissue" in rel:
        expressed = rel["gene_expressed_in_tissue"]
        expressed = expressed[expressed.src_id.isin(genes)]
        tissues = list(expressed.sort_values("weight", ascending=False).dst_id.drop_duplicates()[:3])

    links = [(d, disease, r) for r, group in chosen.items() for d in group]
    links += [(disease, g, "disease_associated_gene") for g in genes if g in associated.index]
    links += [(d, g, "drug_targets_gene") for d in shown_drugs for g in targets.get(d, []) if g in genes]
    ppi = rel["gene_interacts_gene"]
    ppi = ppi[ppi.src_id.isin(genes) & ppi.dst_id.isin(genes)]
    pairs = {tuple(sorted(p)) for p in zip(ppi.src_id, ppi.dst_id) if p[0] != p[1]}
    links += [(a, b, "gene_interacts_gene") for a, b in sorted(pairs)]
    links += [(g, p, "gene_in_pathway") for g, p in zip(member.src_id, member.dst_id) if p in pathways]
    links += [(disease, p, "disease_subclass_of") for p in parents]
    links += [(disease, p, "disease_has_phenotype") for p in phenotypes]
    if tissues:
        links += [(g, t, "gene_expressed_in_tissue") for g, t in zip(expressed.src_id, expressed.dst_id)
                  if t in tissues]
    return disease, shown_drugs, genes, pathways, parents, phenotypes, tissues, links


def draw_example(example, name, path):
    disease, drugs, genes, pathways, parents, phenotypes, tissues, links = example

    def column(items, x, top, bottom):
        step = (top - bottom) / max(len(items) - 1, 1)
        return {item: (x, top - i * step) for i, item in enumerate(items)}

    position = {disease: (4.4, 11.6)}
    position.update(column(parents + phenotypes, 8.4, 12.9, 9.5 if phenotypes else 10.9))
    position.update(column(drugs, 0.0, 9.4, 0.4))
    position.update(column(genes, 5.6, 9.2, 0.0))
    position.update(column(pathways, 9.6, 7.8, 4.2 if tissues else 1.6))
    position.update(column(tissues, 9.6, 2.8, 0.4))
    kind = {disease: "disease", **{d: "disease" for d in parents + phenotypes}, **{d: "drug" for d in drugs},
            **{g: "gene" for g in genes}, **{p: "pathway" for p in pathways}, **{t: "tissue" for t in tissues}}
    figure, axis = plt.subplots(figsize=(13, 9.6))
    for a, b, relation in links:
        style = dict(RELATIONS[relation][6])
        bend = 0.0
        if relation == "gene_interacts_gene":  # curve to the left of the gene column
            bend = -0.45 if position[a][1] < position[b][1] else 0.45
        axis.add_patch(FancyArrowPatch(position[a], position[b], connectionstyle=f"arc3,rad={bend}",
                                       arrowstyle="-", color=style["color"], linewidth=style["lw"],
                                       linestyle=style["ls"], zorder=1))

    def short(text, limit=44):
        return text if len(text) <= limit else text[: limit - 1] + "…"

    for node, (x, y) in position.items():
        axis.scatter([x], [y], s=520 if node == disease else 230, color=NODE_COLOR[kind[node]],
                     edgecolor="white", linewidth=2, zorder=2)
        box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
        if node == disease:
            axis.text(x, y + 0.55, name[node], ha="center", fontsize=13, fontweight="bold", color=INK, zorder=3)
        elif kind[node] == "drug":
            axis.text(x - 0.25, y, short(name[node].title(), 30), ha="right", va="center", fontsize=10,
                      color=INK, zorder=3)
        elif kind[node] == "gene":
            axis.text(x + 0.22, y + 0.28, name[node], ha="left", va="center", fontsize=10, color=INK, bbox=box,
                      zorder=3)
        else:
            axis.text(x + 0.25, y, short(name[node]), ha="left", va="center", fontsize=10, color=INK, bbox=box,
                      zorder=3)

    used = list(dict.fromkeys(relation for _, _, relation in links))
    edge_keys = [Line2D([], [], color=RELATIONS[r][6]["color"], lw=RELATIONS[r][6]["lw"],
                        ls=RELATIONS[r][6]["ls"], label=r) for r in RELATIONS if r in used]
    node_keys = [Line2D([], [], marker="o", ls="", ms=11, color=c, label=t) for t, c in NODE_COLOR.items()
                 if t in kind.values()]
    first = axis.legend(handles=node_keys, loc="upper left", frameon=False, title="Nodes", fontsize=10,
                        bbox_to_anchor=(-0.01, 1.0))
    axis.add_artist(first)
    axis.legend(handles=edge_keys, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False,
                fontsize=9.5, title="Edges", handlelength=3.2)
    axis.set_title(f"A small real part of the graph around {name[disease]} (a selection of its connections)",
                   fontsize=13, color=INK, loc="left")
    axis.set_xlim(-3.6, 13.8)
    axis.set_ylim(-0.6, 13.4)
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Describe and draw a knowledge graph.")
    parser.add_argument("--kg", default=str(PROJECT / "data" / "Dataset_v3_pheno"))
    parser.add_argument("--out", default=str(PROJECT / "results" / "graph_overview"))
    parser.add_argument("--disease", default="cystic fibrosis", help="disease shown in the example picture")
    args = parser.parse_args()
    folder, out = Path(args.kg), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_parquet(folder / "kg_full_nodes.parquet")
    edges = pq.read_table(folder / "kg_full_edges.parquet",
                          columns=["src_id", "relation", "dst_id", "weight"]).to_pandas()
    name = dict(zip(nodes.node_id, nodes["name"].fillna(nodes.node_id)))
    kind = dict(zip(nodes.node_id, nodes.node_type))
    node_count = nodes.node_type.value_counts().to_dict()
    edge_count = edges.relation.value_counts().to_dict()
    unknown = set(edge_count) - set(RELATIONS)
    if unknown:
        raise SystemExit(f"describe these relations first: {unknown}")

    draw_schema(node_count, edge_count, out / "schema.png")
    example = pick_example(edges, name, kind, args.disease)
    draw_example(example, name, out / "example.png")

    degree = pd.concat([edges.src_id, edges.dst_id]).value_counts()
    node_rows = []
    for node_type, meaning in NODE_TEXT.items():
        group = nodes[nodes.node_type == node_type]
        if len(group):
            sample = group.node_id.map(degree).fillna(0).idxmax()  # the best-connected one as the example
            node_rows.append(f"| `{node_type}` | {len(group):,} | {meaning} | "
                             f"`{nodes.node_id[sample]}` ({name[nodes.node_id[sample]]}) |")
    edge_rows, training_rows = [], []
    for relation, (src, dst, meaning, weight, table, use, _) in RELATIONS.items():
        if relation in edge_count:
            edge_rows.append(f"| `{relation}` | {src} → {dst} | {edge_count[relation]:,} | {meaning} |")
            training_rows.append(f"| `{relation}` | {weight} | `{table}` | {use} |")
    drugs = nodes[nodes.node_type == "drug"]
    with_features = len(pd.read_parquet(folder / "drug_features.parquet", columns=["node_id"]))
    text = f"""# Knowledge graph overview

Built from Open Targets by `data_pipeline/build_kg.py` (`{folder.name}/`). This file and its
pictures are made by `data_pipeline/describe_graph.py`.

**Total:** {len(nodes):,} nodes of {len(node_rows)} types, {len(edges):,} edges of {len(edge_rows)} types.
The safety edge type is stored but not used in training.

## Schema

![Schema of the knowledge graph](schema.png)

Arrows show the direction stored in the file. At load time the model also adds the reverse of
every edge type, so information flows both ways.

## Node types

| Type | Count | What it is | Example (best connected) |
|---|---|---|---|
{chr(10).join(node_rows)}

Node columns: `node_id`, `node_type`, `name`, `idx`; drugs also have `smiles` and `drug_type`;
diseases have `vague` ({int(nodes.vague.sum()):,} marked as symptom, measurement or very broad).

**Drug features:** {with_features:,} of {len(drugs):,} drugs have a structure fingerprint (from SMILES).
These are attached to drug nodes; they are not separate nodes or edges.

## Edge types

| Relation | From → to | Edges | Meaning |
|---|---|---|---|
{chr(10).join(edge_rows)}

| Relation | Weight | Open Targets table | Use in training |
|---|---|---|---|
{chr(10).join(training_rows)}

## A real example

![Part of the graph around one disease](example.png)

This shows only a handful of the connections of **{name[example[0]]}**, chosen to be readable.
The full graph is far too large to draw.

## What is not in the graph

- No separate protein nodes: a gene stands for its protein.
- No chemical compounds other than drugs.
- Reasons for stopped trials are edge columns (`stop_category`, `why_stopped`), not nodes.
"""
    (out / "graph_overview.md").write_text(text)
    print(f"written to {out}: graph_overview.md, schema.png, example.png")


if __name__ == "__main__":
    main()
