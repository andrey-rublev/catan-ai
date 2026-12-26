"""Shared policy and win-value network."""
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from catan.engine import ACTION_SPACE_SIZE, TRADE_ACTION_SPACE_SIZE
from .encode import INPUT_SIZE, TRADE_INPUT_SIZE, TILES, VERTICES
from .rollout import check_values
from .search import DraftOpeningSearch, SearchConfig, load_config
from .trader_install_config import trade_mode, trade_settings


class PolicyValue(nn.Module):
    def __init__(self, hidden: int = 256, blocks: int = 0, *, trades: bool = False):
        super().__init__()
        self.hidden = hidden
        self.trades = trades
        self.first = nn.Linear(TRADE_INPUT_SIZE if trades else INPUT_SIZE, hidden)
        self.arch = {"blocks": blocks}
        if trades:
            self.arch["trades"] = True
        self.search: SearchConfig | None = None
        self.trade_search: str | None = None
        self.trade_settings: dict | None = None
        # An optional second network of the same shape. It judges positions, and this one ranks moves.
        self.values: dict[str, np.ndarray] | None = None
        if blocks:
            # Bottleneck blocks keep the CPU rollout working set small.
            inner = max(1, hidden // 2)
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, inner),
                              nn.ReLU(), nn.Linear(inner, hidden))
                for _ in range(blocks)
            ])
            self.norm = nn.LayerNorm(hidden)
            self.production = nn.Linear(20, hidden, bias=False)
            self.context = nn.Linear(hidden, 2 * VERTICES[1])
        else:
            self.second = nn.Linear(hidden, hidden)
        self.policy = nn.Linear(hidden, TRADE_ACTION_SPACE_SIZE if trades else ACTION_SPACE_SIZE)
        self.value = nn.Linear(hidden, 1)
        self.site = nn.Linear(VERTICES[1], 2, bias=False)
        # Start close to uniform, with a prior near a four-way tie.
        nn.init.normal_(self.policy.weight, std=0.01)
        nn.init.zeros_(self.policy.bias)
        nn.init.zeros_(self.site.weight)
        nn.init.constant_(self.value.bias, -1.1)

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        offset = TILES[0] * TILES[1]
        vertices = x[..., offset:offset + VERTICES[0] * VERTICES[1]].unflatten(-1, VERTICES)
        sites = self.site(vertices)
        if self.arch["blocks"]:
            levels = vertices[..., :4] + 2 * vertices[..., 4:8]
            income = levels.transpose(-2, -1) @ vertices[..., 16:]
            h = self.first(x) + self.production(income.flatten(-2))
            for block in self.blocks:
                h = h + block(h)
            h = self.norm(h)
            # Shared, state-dependent production/port weights at every site.
            sites = sites + vertices @ self.context(h).unflatten(-1, (2, VERTICES[1])).transpose(-2, -1)
        else:
            h = torch.relu(self.second(torch.relu(self.first(x))))
        logits = self.policy(h)
        logits[..., 77:185] += sites.transpose(-2, -1).flatten(-2)
        return logits.masked_fill(~mask, -torch.inf), self.value(h).squeeze(-1).sigmoid()

    def networks(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        return self._arrays(), self.values

    def cpu_weights(self) -> dict[str, np.ndarray]:
        if self.values is not None:
            raise ValueError("This model has a separate value network. Use networks()")
        return self._arrays()

    def _arrays(self) -> dict[str, np.ndarray]:
        return {k: v.cpu().numpy().copy() for k, v in self.state_dict().items()}


@torch.no_grad()
def warm_start_v5(source: PolicyValue) -> PolicyValue:
    """Preserve every legacy parameter. New public inputs initially have no effect."""
    if source.trades:
        raise ValueError("Expected a legacy checkpoint")
    model = PolicyValue(source.hidden, **source.arch, trades=True)
    model.first.weight.zero_()
    model.policy.weight[ACTION_SPACE_SIZE:].normal_(std=.001)
    dest = model.state_dict()
    for key, tensor in source.state_dict().items():
        dest[key][tuple(slice(n) for n in tensor.shape)].copy_(tensor)
    model.search = source.search
    return model.eval()


def load_model(checkpoint: str | Path, device: str = "cpu") -> PolicyValue:
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PolicyValue(data["hidden"], **data.get("arch", {}))
    model.trade_settings = trade_settings(data)
    if data.get("search"):
        model.search = load_config(data["search"])
    model.trade_search = trade_mode(data.get("trade_search"), learned=model.trades,
                                   planner=model.search is not None)
    model.load_state_dict(data["model"])
    if "values" in data:
        if model.trade_search is None:
            raise ValueError("A value network requires a legacy policy with trade search")
        model.values = check_values({k: v.numpy() for k, v in data["values"].items()}, model._arrays())
    elif isinstance(model.search, DraftOpeningSearch):
        raise ValueError("Draft coefficients require a separate value network")
    return model.to(device).eval()
