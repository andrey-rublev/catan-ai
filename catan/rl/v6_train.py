"""Learner-only torch code. Published state_dicts remain strict PolicyValue models."""
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Iterator

import numpy as np
import torch
from torch import Tensor, nn

from catan.engine import ACTION_SPACE_SIZE
from .model import PolicyValue, load_model
from .train import save


@torch.no_grad()
def warm_start(source: PolicyValue, width: int | None = None,
               blocks: int | None = None) -> PolicyValue:
    """Widen a residual trunk without changing the moments seen by LayerNorm."""
    n, depth = source.hidden, source.arch["blocks"]
    width = n if width is None else width
    blocks = depth if blocks is None else blocks
    if source.trades or not depth or width < n or blocks < depth:
        raise ValueError("Expected a legacy residual champion and non-shrinking dimensions")
    model = PolicyValue(width, blocks)
    model.search = source.search
    scale = sqrt(width / n)
    params = model.state_dict()
    for key, old in source.state_dict().items():
        dest = params[key]
        if width == n:
            dest.copy_(old)
        elif key.startswith(("first.", "production.")) or key.split(".")[-2] == "3":
            # Append the old row mean, then scale the entire residual stream.
            # Each sum of residuals therefore has the old variance, even for
            # odd/nonmultiple widths. New bottleneck outputs initially contribute 0.
            pad = old.mean(0, keepdim=True).expand(width - n, *old.shape[1:])
            dest.zero_()
            expanded = torch.cat((old, pad)) * scale
            dest[tuple(slice(k) for k in expanded.shape)].copy_(expanded)
        elif key.startswith("norm.") or key.split(".")[-2] == "0":
            dest[:n].copy_(old / scale if key.endswith("weight") else old)
        elif key.split(".")[-2] == "1":
            # Keep random incoming weights for the new ReLU units.
            dest[:len(old)].zero_()
            dest[tuple(slice(k) for k in old.shape)].copy_(old)
        else:
            dest.zero_()
            dest[tuple(slice(k) for k in old.shape)].copy_(old)
    for block in model.blocks[depth:]:
        block[3].weight.zero_()
        block[3].bias.zero_()
    return model.eval()


def replay_paths(root: Path, generation: int, keep: int) -> list[Path]:
    paths = []
    for n in range(max(1, generation - keep + 1), generation + 1):
        shards = sorted((root / str(n) / "replay").glob("*.npz"))
        if not shards:
            raise FileNotFoundError(f"Missing replay for generation {n}")
        paths.extend(shards)
    return paths


def batches(paths: list[Path], rng: Random, batch: int, device: str
            ) -> Iterator[dict[str, Tensor]]:
    """Shuffle shards and then decisions within bounded windows, independent of replay size."""
    rng.shuffle(paths)
    for start in range(0, len(paths), 8):
        group = []
        for path in paths[start:start + 8]:
            with np.load(path) as data:
                group.append(dict(data))
        rows = {key: torch.from_numpy(np.concatenate([part[key] for part in group])).to(device)
                for key in group[0] if key != "mask"}
        rows["mask"] = torch.from_numpy(np.unpackbits(
            np.concatenate([part["mask"] for part in group]), axis=1,
            count=ACTION_SPACE_SIZE).view(bool)).to(device)
        rows["obs"] = rows["obs"].float()
        for ids in torch.randperm(len(rows["obs"]), device=device).split(batch):
            yield {key: field[ids] for key, field in rows.items()}


def policy_loss(logits: Tensor, target: Tensor, searched: Tensor) -> Tensor:
    # Zero mass at an illegal action must not multiply negative infinity.
    logp = logits.log_softmax(-1).masked_fill(~logits.isfinite(), 0.)
    ce = -(target * logp).sum(-1)
    return (ce * searched).sum() / searched.sum().clamp_min(1)


def train(source: Path, destination: Path, paths: list[Path], generation: int,
          seed: int, device: str, epochs: int, batch: int, lr: float) -> dict:
    start = perf_counter()
    torch.manual_seed(seed)
    rng = Random(seed)
    model = load_model(source, device).train()
    margin = nn.Linear(model.hidden, 1).to(device)
    params = [*model.parameters(), *margin.parameters()]
    optimizer = torch.optim.Adam(params, lr=lr)
    if generation > 1:
        previous = torch.load(source, map_location="cpu", weights_only=True)
        margin.load_state_dict(previous["margin"])
        optimizer.load_state_dict(previous["optimizer"])

    # Tap the existing normalized trunk without adding keys to serving weights.
    features: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        features.append(output)

    totals = torch.zeros(5, device=device)
    with model.norm.register_forward_hook(capture):
        for _ in range(epochs):
            for rows in batches(paths, rng, batch, device):
                logits, value = model(rows["obs"], rows["mask"])
                gap = margin(features.pop()).squeeze(-1)
                policy = policy_loss(logits, rows["target"], rows["searched"])
                mse = (value - rows["outcome"]).square().mean()
                aux = (gap - rows["margin"]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                (policy + mse + .1 * aux).backward()
                nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                count, searched = len(value), rows["searched"].sum()
                totals[:3] += torch.stack((policy * searched, mse * count, aux * count)).detach()
                totals[3] += count
                totals[4] += searched
    ce, mse_sum, aux_sum, count, searched = totals.tolist()
    stats = dict(policy_loss=ce / searched, value_mse=mse_sum / count, margin_mse=aux_sum / count,
                 replay_decisions=int(count / epochs), replay_searched=int(searched / epochs))
    save(dict(model=model.cpu().state_dict(), hidden=model.hidden, arch=model.arch,
              search=asdict(model.search), margin=margin.cpu().state_dict(),
              optimizer=optimizer.state_dict(), update=generation, training=stats), destination)
    return dict(**stats, train_seconds=perf_counter() - start)
