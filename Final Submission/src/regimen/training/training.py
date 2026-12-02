"""
Training and validation for one seed. This file does no loading and no splitting: it is
given a `data` object (see split.SplitData) that provides the graphs and the pairs.

Run it through scripts/train_local.py or scripts/train_hpc.py.

Each epoch the training pairs are cut into `steps_per_epoch` parts. One step per part:
the graph shows everything except that part's pairs, and the model is asked about them
plus random negatives. Validation runs every `val_every` epochs and is scored on the main
disease group (see config.MIN_APPROVED_MAIN).

Early stopping: training ends when `select_metric` has not gained at least `min_delta` for
`patience` validations in a row (never before `min_epochs`), or at `epochs`.

Saved in the seed's folder:
    last.pt      overwritten after every epoch; used to resume
    best.pt      the model with the best validation score so far
    history.csv  one row per epoch
"""
from __future__ import annotations

import os
import random
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from regimen import config as hp
from regimen.training.evaluate import evaluate_split
from regimen.models.model import RegimenModel

SELECT_METRICS = ("combined", "auprc", "auroc", "mrr", "hits@10", "hits@50", "hits@100", "median_rank")
MAY_CHANGE_ON_RESUME = ("epochs", "patience", "min_epochs")


@dataclass
class TrainConfig:
    """Settings of one training run. Values and their meaning are in config.py."""

    epochs: int = hp.EPOCHS
    steps_per_epoch: int = hp.STEPS_PER_EPOCH
    val_every: int = hp.VAL_EVERY
    patience: int = hp.PATIENCE
    min_epochs: int = hp.MIN_EPOCHS
    min_delta: float = hp.MIN_DELTA
    negatives_per_positive: int = hp.NEGATIVES_PER_POSITIVE
    negatives_all_drugs: float = hp.NEGATIVES_ALL_DRUGS
    select_metric: str = hp.SELECT_METRIC
    rank_diseases: int = hp.RANK_DISEASES
    lr: float = hp.LR
    weight_decay: float = hp.WEIGHT_DECAY
    grad_clip: float = hp.GRAD_CLIP
    dim: int = hp.DIM
    gnn_layers: int = hp.GNN_LAYERS
    heads: int = hp.HEADS
    num_sab: int = hp.NUM_SAB
    ff_mult: int = hp.FF_MULT
    dropout: float = hp.DROPOUT
    drug_features: bool = hp.USE_DRUG_FEATURES
    drug_id_dropout: float = hp.DRUG_ID_DROPOUT
    failed_loss_multiplier: float = hp.FAILED_LOSS_MULTIPLIER
    rank_loss_share: float = hp.RANK_LOSS_SHARE
    bypass_single: bool = hp.BYPASS_SINGLE_DRUG


class StopRequest:
    """Becomes true when the time budget is nearly used up or the job is signalled."""

    def __init__(self, max_minutes=None):
        self.deadline = None if max_minutes is None else time.monotonic() + 60 * max_minutes
        self.reason = None
        for name in ("SIGTERM", "SIGINT", "SIGUSR1"):  # preemption, Ctrl+C, Slurm time warning
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self._on_signal)

    def _on_signal(self, signum, _frame):
        self.reason = f"received {signal.Signals(signum).name}"

    def check(self, next_step_seconds: float = 0.0) -> bool:
        if self.reason is None and self.deadline is not None:
            if time.monotonic() + 2 * next_step_seconds >= self.deadline:
                self.reason = "time budget used up"
        return self.reason is not None


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


def atomic_write(path: Path, write):
    """Write to a temporary file, then rename, so a killed job cannot leave half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # unique, as array jobs share a folder
    write(tmp)
    os.replace(tmp, path)


def record_validation(state: dict, score: float, epoch: int, min_delta: float) -> bool:
    """
    Updates the early-stopping state with a new validation score (higher is better).
    Returns True if this is the best score so far. Any gain makes a new best; only a gain
    of more than `min_delta` over the last real gain resets the patience count.
    """
    improved = state["best_score"] is None or score > state["best_score"]
    if improved:
        state.update(best_score=score, best_epoch=epoch)
    if state.get("wait_score") is None or score > state["wait_score"] + min_delta:
        state.update(wait_score=score, stale=0)
    else:
        state["stale"] += 1
    return improved


def stop_reason(state: dict, config: TrainConfig):
    """Why training is over, or None if it should go on."""
    if state["stale"] >= config.patience and state["epoch"] >= config.min_epochs:
        return (f"early stopping: {config.select_metric} gained less than {config.min_delta} over the last "
                f"{state['stale']} validations")
    if state["epoch"] >= config.epochs:
        return f"reached the limit of {config.epochs} epochs"
    return None


def _rank_loss(model, node_emb, data, asked, generator, device) -> torch.Tensor:
    """Sampled softmax: each approved drug against other drugs for the same disease."""
    approved = (asked.labels == 1) & ~asked.trial
    disease = asked.disease_idx[approved]
    drugs, valid = data.rank_candidates(asked.drug_idx[approved, 0], disease, generator)
    width = drugs.size(1)
    flat = drugs.reshape(-1, 1).to(device)
    logits = model.score(node_emb, flat, torch.zeros_like(flat, dtype=torch.bool),
                         disease.repeat_interleave(width).to(device)).view(-1, width)
    logits = logits.masked_fill(~valid.to(device), float("-inf"))
    return F.cross_entropy(logits.float(), torch.zeros(len(logits), dtype=torch.long, device=device))


def _train_epoch(model, optimizer, data, train, config, device, generator) -> float:
    features = data.drug_features if model.config.drug_feature_dim else None
    kinds = ((train.labels == 1) & ~train.trial, train.trial, train.labels == 0)  # approved, trial, failed
    part_of = torch.empty(len(train), dtype=torch.long)
    for rows in (torch.nonzero(kind).squeeze(1) for kind in kinds):  # every part gets its share of each
        order = rows[torch.randperm(len(rows), generator=generator)]
        part_of[order] = torch.arange(len(order)) % config.steps_per_epoch

    model.train()
    losses = []
    for part in range(config.steps_per_epoch):
        asked = train.take(torch.nonzero(part_of == part).squeeze(1))
        graph = data.train_graph(asked)
        # a node with no edge left in this step is "unknown", as it would be in validation and testing
        emb_index = model.encoder.make_emb_index(data.seen_nodes(asked), data.node_type).to(device)
        if features is not None and config.drug_id_dropout > 0:
            # hide some drugs' own embeddings, so their structure features have to carry them
            hidden = torch.rand(data.num_drugs, generator=generator) < config.drug_id_dropout
            hidden &= data.has_structure
            unknown_drug = data.num_nodes + 0  # drugs are node type 0
            emb_index[: data.num_drugs][hidden.to(device)] = unknown_drug

        # random negatives are drawn for approved pairs only; weak trial positives bring none
        drug, disease = data.sample_negatives(asked.disease_idx[(asked.labels == 1) & ~asked.trial],
                                              config.negatives_per_positive, generator, config.negatives_all_drugs)
        size = asked.drug_idx.size(1)
        drug_idx = torch.cat([asked.drug_idx, F.pad(drug.unsqueeze(1), (0, size - 1))])
        pad_mask = torch.cat([asked.pad_mask, (torch.arange(size) > 0).expand(len(drug), -1)])
        disease_idx = torch.cat([asked.disease_idx, disease])
        labels = torch.cat([asked.labels, torch.zeros(len(drug))]).to(device)
        # failed and trial pairs count as much as their |weight|; then positives and negatives are balanced
        own = asked.weight
        if config.failed_loss_multiplier != 1:
            own = torch.where(asked.labels == 0, own * config.failed_loss_multiplier, own)
        weight = torch.cat([own, torch.ones(len(drug))]).to(device)
        positive_weight = (weight * labels).sum()
        balance = (weight * (1 - labels)).sum() / positive_weight.clamp(min=1e-8)

        optimizer.zero_grad(set_to_none=True)
        node_emb = model.encode_graph(graph, emb_index, features)
        logits = model.score(node_emb, drug_idx.to(device), pad_mask.to(device), disease_idx.to(device))
        loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weight, pos_weight=balance)
        if config.rank_loss_share > 0:
            loss = ((1 - config.rank_loss_share) * loss
                    + config.rank_loss_share * _rank_loss(model, node_emb, data, asked, generator, device))
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()}; try a lower --lr")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def train_seed(data, config: TrainConfig, seed: int, seed_dir: Path, stop: StopRequest, device) -> bool:
    """Returns True when training for this seed is finished, False if it was interrupted."""
    if config.select_metric not in SELECT_METRICS:
        raise SystemExit(f"--select_metric must be one of {SELECT_METRICS}")
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_file, last_file = seed_dir / "best.pt", seed_dir / "last.pt"
    fingerprint, settings = data.fingerprint(), asdict(config)

    last = torch.load(last_file, map_location="cpu", weights_only=True) if last_file.exists() else None
    if last is not None:
        saved = last["settings"]
        changed = {k: (saved.get(k), v) for k, v in settings.items()  # a setting the checkpoint lacks counts too
                   if k not in MAY_CHANGE_ON_RESUME and saved.get(k) != v}
        if changed or last["fingerprint"] != fingerprint:
            raise SystemExit(f"{last_file} belongs to a different run (changed settings (saved, now): {changed}; "
                             f"same data: {last['fingerprint'] == fingerprint}). Use a new --run_dir.")

    train, val = data.pairs("train"), data.pairs("val")
    positives = int(((train.labels == 1) & ~train.trial).sum())
    if not 2 <= config.steps_per_epoch <= positives:
        raise SystemExit(f"--steps_per_epoch must be between 2 and the number of training positives ({positives})")
    if not 0 <= config.negatives_all_drugs <= 1:
        raise SystemExit("--negatives_all_drugs must be between 0 and 1")
    if not 0 <= config.drug_id_dropout < 1:
        raise SystemExit("--drug_id_dropout must be at least 0 and below 1")
    if not 0 < val.labels.sum() < len(val):
        raise SystemExit("validation needs both positive and negative pairs")
    if not 0 <= config.rank_loss_share < 1 or config.failed_loss_multiplier < 0:
        raise SystemExit("--rank_loss_share must be at least 0 and below 1; --failed_loss_multiplier not negative")
    if config.patience < 1 or config.min_delta < 0:
        raise SystemExit("--patience must be at least 1 and --min_delta must not be negative")

    set_seed(seed)
    feature_dim = 0
    if config.drug_features:
        if data.drug_features is None:
            print("note: this graph has no drug features; training without them", flush=True)
        else:
            feature_dim = data.drug_features.size(1)
    model_config = data.model_config(dim=config.dim, gnn_layers=config.gnn_layers, heads=config.heads,
                                     num_sab=config.num_sab, ff_mult=config.ff_mult,
                                     dropout=config.dropout, drug_feature_dim=feature_dim,
                                     bypass_single=config.bypass_single)
    model = RegimenModel(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    emb_index = model.encoder.make_emb_index(data.seen_nodes(), data.node_type).to(device)
    sign = -1.0 if config.select_metric == "median_rank" else 1.0  # stored score: higher is better

    state = {"epoch": 0, "best_score": None, "best_epoch": 0, "stale": 0, "history": [], "finished": False}
    if last is not None:
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        state = last["state"]
        torch.set_rng_state(last["rng"])
        if device.type == "cuda" and last["cuda_rng"] is not None:
            torch.cuda.set_rng_state(last["cuda_rng"])

    def done():
        return stop_reason(state, config) is not None

    if done():
        print(f"seed {seed}: training already finished at epoch {state['epoch']} ({stop_reason(state, config)})",
              flush=True)
        return True
    if last is not None:
        print(f"seed {seed}: resuming after epoch {state['epoch']}", flush=True)

    def checkpoint(**extra):
        return {"model_config": model_config.to_dict(), "model": model.state_dict(), "emb_index": emb_index.cpu(),
                "settings": settings, "fingerprint": fingerprint, "seed": seed, **extra}

    seconds = 0.0
    while not done():
        if stop.check(seconds):
            return False
        start = time.monotonic()
        epoch = state["epoch"] + 1
        # the parts and random negatives depend only on (seed, epoch), so resuming repeats them
        generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
        loss = _train_epoch(model, optimizer, data, train, config, device, generator)
        state["epoch"] = epoch
        row = {"epoch": epoch, "train_loss": loss}
        message = f"seed {seed} epoch {epoch:>4} | train loss {loss:.4f}"

        if epoch % config.val_every == 0 or epoch == config.epochs:
            result = evaluate_split(model, data, "val", emb_index,
                                    max_diseases=config.rank_diseases or None, seed=seed)
            metrics = result["metrics_main"]  # the best model is chosen on the main disease group
            if np.isnan(metrics.get(config.select_metric, np.nan)):
                raise SystemExit(f"validation {config.select_metric} is not defined on this split")
            score = sign * metrics[config.select_metric]
            improved = record_validation(state, score, epoch, config.min_delta)
            if improved:
                atomic_write(best_file, lambda f: torch.save(checkpoint(epoch=epoch, val=metrics), f))
            row.update({f"val_{k}": metrics[k]
                        for k in ("combined", "auprc", "auroc", "mrr", "hits@100", "median_rank")})
            row["validations_without_gain"] = state["stale"]
            row.update({f"val_all_{k}": result["metrics"][k] for k in ("auprc", "mrr", "hits@100")})
            message += (f" | val AUPRC {metrics['auprc']:.4f} AUROC {metrics['auroc']:.4f} "
                        f"MRR {metrics['mrr']:.4f} hits@100 {metrics['hits@100']:.3f}"
                        f"{'  * best' if improved else ''} (no gain: {state['stale']}/{config.patience})")

        seconds = time.monotonic() - start
        state["history"].append({**row, "seconds": seconds})
        state["finished"] = done()
        state["stop_reason"] = stop_reason(state, config)
        resume = checkpoint(
            state=state, optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
        )
        atomic_write(last_file, lambda f: torch.save(resume, f))
        atomic_write(seed_dir / "history.csv", lambda f: pd.DataFrame(state["history"]).to_csv(f, index=False))
        print(f"{message} | {seconds:.1f}s", flush=True)
    print(f"seed {seed}: stopped at epoch {state['epoch']} ({stop_reason(state, config)}); "
          f"best model from epoch {state['best_epoch']}", flush=True)
    return True
