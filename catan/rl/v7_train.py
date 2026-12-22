"""Single-device learner. Only import in the parent process."""
from __future__ import annotations

from dataclasses import asdict
from math import cos, pi
from pathlib import Path
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .model import load_model
from .train import save
from .v6_train import batches, policy_loss, warm_start

if TYPE_CHECKING:
    from .v7 import Settings


def mix(outcome: Tensor, root: Tensor | None, weight: float) -> Tensor:
    """Legacy replay and decisions with no scored root retain terminal labels."""
    if root is None:
        return outcome
    return torch.where(root >= 0, outcome.lerp(root, weight), outcome)


@torch.no_grad()
def update_ema(ema: dict[str, Tensor], model: nn.Module, decay: float) -> None:
    for name, value in model.named_parameters():
        ema[name].lerp_(value, 1 - decay)


def learning_rate(peak: float, step: int, horizon: int) -> float:
    if step <= 150:
        return peak * step / 150
    phase = min(1., (step - 150) / (horizon - 150))
    return peak * (.6 + .4 * cos(pi * phase))


def train(cfg: Settings, source: Path, destination: Path, paths: list[Path],
          generation: int, seed: int, *, passes: int = 1) -> dict:
    start = perf_counter()
    torch.manual_seed(seed)
    rng = Random(seed)
    previous = torch.load(source, map_location="cpu", weights_only=True)
    model = load_model(source)
    if "learner" in previous:
        model.load_state_dict(previous["learner"])
    else:
        model = warm_start(model, cfg.width, cfg.blocks)
    model.to(cfg.device).train()
    margin = nn.Linear(model.hidden, 1).to(cfg.device)
    params = [*model.parameters(), *margin.parameters()]
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    if "learner" in previous:
        margin.load_state_dict(previous["margin"])
        optimizer.load_state_dict(previous["optimizer"])
        ema = {k: v.to(cfg.device) for k, v in previous["model"].items()}
    else:
        ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    initial = step = previous.get("steps", 0) if "learner" in previous else 0
    totals = torch.zeros(5, device=cfg.device)
    features: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        features.append(output)

    with model.norm.register_forward_hook(capture):
        for _ in range(passes):
            for row in batches(paths, rng, cfg.batch, cfg.device):
                step += 1
                lr = learning_rate(cfg.lr, step, cfg.decay_steps)
                optimizer.param_groups[0]["lr"] = lr
                logits, value = model(row["obs"], row["mask"])
                gap = margin(features.pop()).squeeze(-1)
                policy = policy_loss(logits, row["target"], row["searched"])
                target = mix(row["outcome"], row.get("root"), cfg.root_weight)
                mse = (value - target).square().mean()
                aux = (gap - row["margin"]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                (policy + mse + .1 * aux).backward()
                nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                update_ema(ema, model, cfg.ema)
                n, searched = len(value), row["searched"].sum()
                totals[:3] += torch.stack((policy * searched, mse * n, aux * n)).detach()
                totals[3] += n
                totals[4] += searched
    ce, mse_sum, aux_sum, n, searched = totals.tolist()
    stats = dict(policy_loss=ce / searched, value_mse=mse_sum / n, margin_mse=aux_sum / n,
                 replay_decisions=int(n), replay_searched=int(searched), lr=lr,
                 steps=step, updates=step-initial)
    # load_model/export consume only the EMA. Resume restores the unaveraged
    # parameters and the corresponding optimizer, including the auxiliary head.
    save(dict(model=ema, learner=model.state_dict(), margin=margin.state_dict(),
              optimizer=optimizer.state_dict(), steps=step, update=generation,
              hidden=model.hidden, arch=model.arch, search=asdict(model.search)), destination)
    return dict(**stats, train_seconds=perf_counter() - start)
