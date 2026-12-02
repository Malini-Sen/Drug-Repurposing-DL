"""
The proposed architecture (pure PyTorch):

    knowledge graph -> R-GCN -> node embeddings
    drug embeddings of a regimen D -> Set Transformer (SAB -> PMA) -> z_D
    [z_D || h(c)] -> MLP -> logit for (D, c)

Only the network lives here. Loading, splitting, training and testing are separate files.

Self-test: python -m regimen.models.model
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Collection, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from regimen import config as hp

INVERSE_SUFFIX = "__inv"


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to rebuild the model from a checkpoint."""

    num_nodes: int
    relations: Tuple[str, ...]  # as in RelationalGraph.relation_names
    num_node_types: int = 3
    dim: int = hp.DIM
    gnn_layers: int = hp.GNN_LAYERS
    heads: int = hp.HEADS
    num_sab: int = hp.NUM_SAB
    ff_mult: int = hp.FF_MULT
    dropout: float = hp.DROPOUT
    drug_feature_dim: int = 0   # > 0: drugs are node ids 0..n-1 and get input features of this size
    bypass_single: bool = False  # a one-drug regimen is its node embedding; the Set Transformer is not used

    def __post_init__(self):
        object.__setattr__(self, "relations", tuple(self.relations))
        if self.dim % self.heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by heads ({self.heads})")
        if self.gnn_layers < 1 or self.num_sab < 1:
            raise ValueError("gnn_layers and num_sab must be at least 1")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["relations"] = list(self.relations)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "ModelConfig":
        return cls(**d)


# ----------------------------------------------------------------------------- graph
class RelationalGraph:
    """
    Typed graph over global node ids 0..num_nodes-1.

    `edges` maps a relation name to (src, dst, weight). A relation gets an explicit
    inverse (`name__inv`), except those listed in `symmetric`, whose edges are stored in
    both directions under the one name (duplicates in either direction are merged).

    Each message is scaled by |weight| / c_{i,r}, where c_{i,r} is the number of
    neighbours of node i under relation r. The sign of a weight is not used: a relation
    with negative weights has its own matrix W_r, which learns what its edges mean.

    The order of `edges` fixes which weight matrix each relation uses.
    """

    def __init__(self, num_nodes: int, edges: Mapping[str, Sequence], symmetric: Collection[str] = ()):
        self.num_nodes = num_nodes
        self.symmetric = frozenset(symmetric)
        # name -> (src, position of dst in targets, norm, targets)
        self._edges: Dict[str, Tuple[torch.Tensor, ...]] = {}
        for name, (src, dst, weight) in edges.items():
            if name.endswith(INVERSE_SUFFIX):
                raise ValueError(f"'{name}': inverse relations are added automatically")
            self._set(name, src, dst, weight)

    def _set(self, name, src, dst, weight, device=None):
        src = torch.as_tensor(src, dtype=torch.long, device=device)
        dst = torch.as_tensor(dst, dtype=torch.long, device=device)
        weight = torch.as_tensor(weight, dtype=torch.float32, device=src.device)
        if src.dim() != 1 or src.shape != dst.shape or src.shape != weight.shape:
            raise ValueError(f"'{name}': src, dst and weight must be 1-D and the same length")
        if not torch.isfinite(weight).all():
            raise ValueError(f"'{name}': weights must be finite")
        for ids in (src, dst):
            if ids.numel() and (ids.min() < 0 or ids.max() >= self.num_nodes):
                raise ValueError(f"'{name}': node id outside [0, {self.num_nodes})")
        weight = weight.abs()
        if name in self.symmetric:
            low, high = torch.minimum(src, dst), torch.maximum(src, dst)
            keys, position = torch.unique(low * self.num_nodes + high, return_inverse=True)
            weight = weight.new_zeros(len(keys)).scatter_reduce_(0, position, weight, "amax", include_self=False)
            low, high = keys // self.num_nodes, keys % self.num_nodes
            both = low != high
            src, dst = torch.cat([low, high[both]]), torch.cat([high, low[both]])
            self._edges[name] = self._normalise(src, dst, torch.cat([weight, weight[both]]))
        else:
            self._edges[name] = self._normalise(src, dst, weight)
            self._edges[name + INVERSE_SUFFIX] = self._normalise(dst, src, weight)

    @staticmethod
    def _normalise(src, dst, weight):
        targets, position = torch.unique(dst, return_inverse=True)
        count = torch.bincount(position, minlength=len(targets))
        return src, position, weight / count[position].float(), targets

    @property
    def relation_names(self) -> Tuple[str, ...]:
        return tuple(self._edges)

    def relations(self):
        """Per relation: (src, position of dst in targets, norm, targets)."""
        return iter(self._edges.values())

    def edges(self, name: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(src, dst, norm) of one stored relation."""
        src, position, norm, targets = self._edges[name]
        return src, targets[position], norm

    def drop_incoming(self, names: Collection[str], nodes: torch.Tensor) -> "RelationalGraph":
        """
        Copy without the edges of the stored relations `names` that point INTO a node of
        `nodes` (bool per node). A node loses all its incoming edges of that relation, so the
        normalisation of the edges that remain does not change.
        """
        edges = dict(self._edges)
        for name in names:
            src, position, norm, targets = edges[name]
            keep_target = ~nodes.to(targets.device)[targets]
            keep = keep_target[position]
            renumber = torch.cumsum(keep_target.long(), 0) - 1
            edges[name] = (src[keep], renumber[position[keep]], norm[keep], targets[keep_target])
        return self._shallow_copy(edges)

    def replace(self, name: str, src, dst, weight) -> "RelationalGraph":
        """Copy of the graph with the edges of one relation (and its inverse) swapped."""
        if name not in self._edges or name.endswith(INVERSE_SUFFIX):
            raise KeyError(f"unknown relation '{name}'")
        new = self._shallow_copy(self._edges)
        new._set(name, src, dst, weight, device=self._edges[name][0].device)  # keys keep their position
        return new

    def to(self, device) -> "RelationalGraph":
        return self._shallow_copy({n: tuple(t.to(device) for t in e) for n, e in self._edges.items()})

    def _shallow_copy(self, edges) -> "RelationalGraph":
        new = object.__new__(RelationalGraph)
        new.num_nodes, new.symmetric, new._edges = self.num_nodes, self.symmetric, dict(edges)
        return new


# ----------------------------------------------------------------------------- R-GCN
class RGCNLayer(nn.Module):
    """
    h_i' = W0 h_i + sum_r sum_{j in N_i^r} (|w_ij| / c_{i,r}) W_r h_j

    Computed as sum_r ( sum_j (|w_ij| / c_{i,r}) h_j ) W_r: neighbours are summed first and
    transformed once. The result is the same, and backpropagation does not have to keep a
    vector per edge, which matters on a large graph.
    """

    chunk = hp.EDGE_CHUNK  # edges processed at a time

    def __init__(self, in_dim: int, out_dim: int, num_relations: int):
        super().__init__()
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.rel_weight = nn.Parameter(torch.empty(num_relations, in_dim, out_dim))
        for r in range(num_relations):
            nn.init.xavier_uniform_(self.rel_weight[r])

    def forward(self, h: torch.Tensor, graph: RelationalGraph) -> torch.Tensor:
        out = self.self_loop(h)
        out = out.to(torch.promote_types(out.dtype, torch.float32))
        for r, (src, position, norm, targets) in enumerate(graph.relations()):
            if src.numel() == 0:
                continue
            total = h.new_zeros(len(targets), h.size(1), dtype=out.dtype)
            for s, p, n in zip(src.split(self.chunk), position.split(self.chunk), norm.split(self.chunk)):
                total.index_add_(0, p, h[s].to(out.dtype) * n.unsqueeze(1).to(out.dtype))
            out = out.index_add(0, targets, (total @ self.rel_weight[r].to(out.dtype)))
        return out


class RGCNEncoder(nn.Module):
    """
    Learned node embeddings followed by stacked R-GCN layers. The embedding table has one
    extra "unknown" row per node type, for nodes that would otherwise keep an untrained
    random vector (see make_emb_index).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_nodes = config.num_nodes
        self.relations = config.relations
        self.embedding = nn.Embedding(config.num_nodes + config.num_node_types, config.dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.layers = nn.ModuleList(
            [RGCNLayer(config.dim, config.dim, len(config.relations)) for _ in range(config.gnn_layers)]
        )
        self.dropout = nn.Dropout(config.dropout)
        self.drug_proj = None
        if config.drug_feature_dim:  # no bias: a drug without any feature adds nothing
            self.drug_proj = nn.Sequential(nn.Linear(config.drug_feature_dim, config.dim, bias=False), nn.ReLU(),
                                           nn.Linear(config.dim, config.dim, bias=False))

    def make_emb_index(self, seen: torch.Tensor, node_type: torch.Tensor) -> torch.Tensor:
        """seen: bool (num_nodes,); node_type: long (num_nodes,). Unseen nodes use their type's unknown row."""
        own = torch.arange(self.num_nodes, device=seen.device)
        return torch.where(seen, own, self.num_nodes + node_type.to(seen.device))

    def forward(self, graph: RelationalGraph, emb_index: Optional[torch.Tensor] = None,
                drug_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """drug_features: (num_drugs, drug_feature_dim) for node ids 0..num_drugs-1."""
        if graph.num_nodes != self.num_nodes or graph.relation_names != self.relations:
            raise ValueError(
                f"graph does not match the model: expected {self.num_nodes} nodes and {self.relations}, "
                f"got {graph.num_nodes} nodes and {graph.relation_names}"
            )
        if emb_index is None:
            emb_index = torch.arange(self.num_nodes, device=self.embedding.weight.device)
        h = self.embedding(emb_index)
        if self.drug_proj is not None:
            if drug_features is None:
                raise ValueError("this model uses drug features, but none were given")
            added = self.drug_proj(drug_features)
            h = torch.cat([h[: len(added)] + added, h[len(added):]])
        for i, layer in enumerate(self.layers):
            h = layer(self.dropout(h), graph)
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return h


# ----------------------------------------------------------------------------- Set Transformer
class MAB(nn.Module):
    """Multihead Attention Block (Lee et al., 2019): attention and feed-forward, each residual + LayerNorm."""

    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_mult * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_mult * dim, dim)
        )

    def forward(self, query, key, key_padding_mask=None):
        attended, _ = self.attn(query, key, key, key_padding_mask=key_padding_mask, need_weights=False)
        h = self.norm_attn(query + attended)
        return self.norm_ff(h + self.ff(h))


class SAB(nn.Module):
    """Set Attention Block: self-attention within the set. Permutation-equivariant (no positional encoding)."""

    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.mab = MAB(dim, heads, ff_mult, dropout)

    def forward(self, x, pad_mask):
        return self.mab(x, x, pad_mask)


class PMA(nn.Module):
    """Pooling by Multihead Attention with one learned seed: set -> vector. Permutation-invariant."""

    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * 0.1)
        self.mab = MAB(dim, heads, ff_mult, dropout)

    def forward(self, x, pad_mask):
        return self.mab(self.seed.expand(x.size(0), -1, -1), x, pad_mask).squeeze(1)


class SetTransformer(nn.Module):
    """z_D = PMA(SAB(H_D))"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        args = (config.dim, config.heads, config.ff_mult, config.dropout)
        self.sabs = nn.ModuleList([SAB(*args) for _ in range(config.num_sab)])
        self.pma = PMA(*args)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        for sab in self.sabs:
            x = sab(x, pad_mask)
        return self.pma(x, pad_mask)


# ----------------------------------------------------------------------------- full model
def pad_regimens(regimens: Sequence[Sequence[int]], device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Variable-length lists of drug node ids -> (drug_idx, pad_mask); pad_mask is True at padding."""
    if len(regimens) == 0 or any(len(r) == 0 for r in regimens):
        raise ValueError("need at least one regimen, and every regimen needs at least one drug")
    size = max(len(r) for r in regimens)
    drug_idx = torch.zeros(len(regimens), size, dtype=torch.long)
    pad_mask = torch.ones(len(regimens), size, dtype=torch.bool)
    for i, drugs in enumerate(regimens):
        drug_idx[i, : len(drugs)] = torch.as_tensor(drugs, dtype=torch.long)
        pad_mask[i, : len(drugs)] = False
    return drug_idx.to(device), pad_mask.to(device)


class RegimenModel(nn.Module):
    """
    y(D, c) = sigmoid(MLP([z_D || h(c)])); the model returns the logit.

    encode_graph, pool and score_pooled are separate so that one graph pass serves many
    pairs, and a regimen vector can be reused across diseases when ranking drugs.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = RGCNEncoder(config)
        self.set_encoder = SetTransformer(config)
        self.scorer = nn.Sequential(
            nn.Linear(2 * config.dim, config.dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim, 1),
        )

    def encode_graph(self, graph: RelationalGraph, emb_index: Optional[torch.Tensor] = None,
                     drug_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """-> (num_nodes, dim)"""
        return self.encoder(graph, emb_index, drug_features)

    def pool(self, node_emb, drug_idx, pad_mask) -> torch.Tensor:
        """drug_idx, pad_mask: (batch, max_size) -> regimen vectors (batch, dim)"""
        if pad_mask.all(dim=1).any():
            raise ValueError("a regimen has no drugs (its row of pad_mask is all True)")
        if not self.config.bypass_single:
            return self.set_encoder(node_emb[drug_idx], pad_mask)
        single = (~pad_mask).sum(dim=1) == 1
        first = (~pad_mask).int().argmax(dim=1)
        alone = node_emb[drug_idx.gather(1, first.unsqueeze(1)).squeeze(1)]
        if single.all():
            return alone
        pooled = self.set_encoder(node_emb[drug_idx], pad_mask)  # regimens of several drugs
        return torch.where(single.unsqueeze(1), alone, pooled)

    def score_pooled(self, regimen_vec, disease_vec) -> torch.Tensor:
        return self.scorer(torch.cat([regimen_vec, disease_vec], dim=-1)).squeeze(-1)

    def score(self, node_emb, drug_idx, pad_mask, disease_idx) -> torch.Tensor:
        """-> logits (batch,)"""
        return self.score_pooled(self.pool(node_emb, drug_idx, pad_mask), node_emb[disease_idx])

    def forward(self, graph, drug_idx, pad_mask, disease_idx, emb_index=None, drug_features=None) -> torch.Tensor:
        node_emb = self.encode_graph(graph, emb_index, drug_features)
        return self.score(node_emb, drug_idx, pad_mask, disease_idx)


# ----------------------------------------------------------------------------- self-test
def _check(condition, message: str):
    if not condition:
        raise AssertionError(message)
    print("OK ", message)


def _test_rgcn(device):
    graph = RelationalGraph(3, {"r": ([0, 1], [2, 2], [1.0, -0.5])}).to(device)
    layer = RGCNLayer(2, 2, num_relations=2).to(device)
    h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=device)
    with torch.no_grad():
        eye = torch.eye(2, device=device)
        layer.self_loop.weight.copy_(eye)
        layer.self_loop.bias.zero_()
        layer.rel_weight[0] = 2 * eye   # r
        layer.rel_weight[1] = 3 * eye   # r__inv
        out = layer(h, graph)
    expected = torch.tensor([[4.0, 3.0], [1.5, 2.5], [2.0, 1.5]], device=device)
    _check(torch.allclose(out, expected), "weighted R-GCN layer matches the hand-computed result")

    # sum-first equals the per-edge formula, also when split into chunks
    torch.manual_seed(1)
    n, e = 30, 200
    src, dst = torch.randint(n, (e,)), torch.randint(n, (e,))
    weight = torch.rand(e) - 0.5
    graph = RelationalGraph(n, {"a": (src, dst, weight), "s": (src, dst, weight)}, symmetric=("s",)).to(device)
    layer = RGCNLayer(8, 8, num_relations=3).to(device)
    layer.chunk = 17
    h = torch.randn(n, 8, device=device)
    with torch.no_grad():
        expected = layer.self_loop(h)
        for r, name in enumerate(graph.relation_names):
            s, d, norm = graph.edges(name)
            expected = expected.index_add(0, d, (h[s] @ layer.rel_weight[r]) * norm[:, None])
        _check(torch.allclose(layer(h, graph), expected, atol=1e-5), "sum-first equals the per-edge formula")

    s, d, _ = graph.edges("s")
    pairs = set(zip(s.tolist(), d.tolist()))
    _check(len(pairs) == len(s) and all((b, a) in pairs for a, b in pairs),
           "symmetric relation holds both directions once")


def selftest(device: Optional[str] = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"torch {torch.__version__} on {device}")
    _test_rgcn(device)
    torch.manual_seed(0)

    # 8 drugs (0-7), 6 genes (8-13), 3 diseases (14-16)
    drugs, genes, diseases = list(range(8)), list(range(8, 14)), list(range(14, 17))
    graph = RelationalGraph(17, {
        "targets": (drugs, [genes[i % 6] for i in range(8)], [1.0] * 8),
        "associated": ([diseases[i % 3] for i in range(6)], genes, [0.5] * 6),
        "failed": ([drugs[0]], [diseases[1]], [-0.8]),
        "interacts": (genes[:5], genes[1:], [0.9] * 5),
    }, symmetric=("interacts",)).to(device)
    config = ModelConfig(num_nodes=17, relations=graph.relation_names, dim=16, heads=2)
    model = RegimenModel(config).to(device).eval()
    drug_idx, pad_mask = pad_regimens([[0, 1, 2], [3], [4, 5, 6, 7, 0]], device=device)
    disease_idx = torch.tensor([14, 16, 15], device=device)

    with torch.no_grad():
        h = model.encode_graph(graph)
        logits = model.score(h, drug_idx, pad_mask, disease_idx)
        _check(h.shape == (17, 16) and logits.shape == (3,), "output shapes")
        permuted, mask = pad_regimens([[2, 0, 1]], device=device)
        a = model.score(h, permuted, mask, disease_idx[:1])
        _check(torch.allclose(a, logits[:1], atol=1e-5), "drug order does not change the score")
        alone, mask = pad_regimens([[3]], device=device)
        b = model.score(h, alone, mask, disease_idx[1:2])
        _check(torch.allclose(b, logits[1:2], atol=1e-5), "padding does not change the score")

    model.train()
    labels = torch.tensor([1.0, 0.0, 1.0], device=device)
    loss = F.binary_cross_entropy_with_logits(model(graph, drug_idx, pad_mask, disease_idx), labels)
    loss.backward()
    parts = {"embedding": model.encoder.embedding, "R-GCN": model.encoder.layers,
             "SAB": model.set_encoder.sabs, "PMA": model.set_encoder.pma, "MLP": model.scorer}
    for name, module in parts.items():
        for pname, p in module.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0:
                raise AssertionError(f"{name}.{pname}: missing, zero or non-finite gradient")
    _check(torch.isfinite(loss), "gradients reach the embeddings, R-GCN, SAB, PMA and MLP")

    rebuilt = RegimenModel(ModelConfig.from_dict(config.to_dict())).to(device).eval()
    rebuilt.load_state_dict(model.state_dict())
    model.eval()
    with torch.no_grad():
        same = torch.allclose(model(graph, drug_idx, pad_mask, disease_idx),
                              rebuilt(graph, drug_idx, pad_mask, disease_idx), atol=1e-5)
    _check(same, "model rebuilt from config + weights gives the same output")
    # drug features: two drugs with no edges and no embedding of their own become distinguishable
    config = ModelConfig(num_nodes=17, relations=graph.relation_names, dim=16, heads=2, drug_feature_dim=4)
    model = RegimenModel(config).to(device)
    features = torch.eye(4, device=device).repeat(2, 1)  # 8 drugs
    seen = torch.ones(17, dtype=torch.bool)
    emb_index = model.encoder.make_emb_index(seen, torch.zeros(17, dtype=torch.long)).to(device)
    emb_index[:8] = 17  # every drug uses the shared "unknown drug" row
    no_edges = RelationalGraph(17, {name: ([], [], []) for name in ("targets", "associated", "failed", "interacts")},
                               symmetric=("interacts",)).to(device)
    with torch.no_grad():
        h = model.eval().encode_graph(no_edges, emb_index, features)
    _check(not torch.allclose(h[0], h[1]) and torch.allclose(h[0], h[4]),
           "drug features separate drugs that share the unknown embedding")
    model.train()
    model(graph, drug_idx, pad_mask, disease_idx, drug_features=features).sum().backward()
    _check(all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.drug_proj.parameters()),
           "gradients reach the drug feature layers")
    # one-drug bypass: single drugs are their embedding, larger regimens still use the Set Transformer
    bypass = RegimenModel(ModelConfig(num_nodes=17, relations=graph.relation_names, dim=16, heads=2,
                                      bypass_single=True)).to(device).eval()
    mixed, mask = pad_regimens([[3], [0, 1, 2]], device=device)
    with torch.no_grad():
        h = bypass.encode_graph(graph)
        out = bypass.pool(h, mixed, mask)
        _check(torch.allclose(out[0], h[3]) and torch.allclose(out[1], bypass.set_encoder(h[mixed], mask)[1]),
               "bypass uses the embedding for one drug and the Set Transformer for several")
        # removing the incoming edges of one node leaves other nodes' messages unchanged
        gone = torch.zeros(17, dtype=torch.bool)
        gone[8] = True
        cut = graph.drop_incoming(graph.relation_names, gone)
        remaining = sum(len(cut.edges(n)[0]) for n in cut.relation_names)
        into = sum(int((graph.edges(n)[1] == 8).sum()) for n in graph.relation_names)
        total = sum(len(graph.edges(n)[0]) for n in graph.relation_names)
        _check(into > 0 and remaining == total - into and
               all(not (cut.edges(n)[1] == 8).any() for n in cut.relation_names),
               "drop_incoming removes exactly the edges into the chosen node")
    print("self-test passed")


if __name__ == "__main__":
    selftest()
