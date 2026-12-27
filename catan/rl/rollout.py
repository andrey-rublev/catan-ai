"""Batched CPU self-play. Spawned workers have no PyTorch or CUDA dependency."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from catan.engine import Game
from .config import Config
from .encode import TILES, TO_ENGINE, VERTICES, decision
from .opponents import HEURISTIC, Opponent, baseline

Weights = dict[str, np.ndarray]


def check_values(values: Weights, policy: Weights) -> Weights:
    """A separate value network must have exactly the arrays of the network that ranks moves."""
    if values.keys() != policy.keys():
        raise ValueError("Missing or unexpected arrays in the value network")
    for key, array in values.items():
        if array.shape != policy[key].shape or array.dtype != policy[key].dtype or not np.isfinite(array).all():
            raise ValueError(f"Invalid array in the value network: {key}")
    return values


def _linear(w: Weights, name: str, inputs: np.ndarray) -> np.ndarray:
    return inputs @ w[name + ".weight"].T + w[name + ".bias"]


def _trunk(w: Weights, x: np.ndarray, sites: np.ndarray, *, skip_zeros: bool = False,
           first: np.ndarray | None = None) -> np.ndarray:
    """Hidden features shared by the policy and the value."""
    def linear(name: str, inputs: np.ndarray) -> np.ndarray:
        return _linear(w, name, inputs)

    def normalize(name: str, inputs: np.ndarray) -> np.ndarray:
        centered = inputs - inputs.mean(-1, keepdims=True)
        scale = np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-5)
        return centered / scale * w[name + ".weight"] + w[name + ".bias"]

    if first is not None:
        h = first
    elif skip_zeros:
        used = np.flatnonzero(x.any(0))
        h = x[:, used] @ w["first.weight"][:, used].T + w["first.bias"]
    else:
        h = linear("first", x)
    if "norm.weight" in w:
        levels = sites[:, :, :4] + 2 * sites[:, :, 4:8]
        income = levels.transpose(0, 2, 1) @ sites[:, :, 16:]
        h += income.reshape(len(x), -1) @ w["production.weight"].T
        i = 0
        while f"blocks.{i}.0.weight" in w:
            prefix = f"blocks.{i}."
            z = np.maximum(linear(prefix + "1", normalize(prefix + "0", h)), 0)
            h += linear(prefix + "3", z)
            i += 1
        return normalize("norm", h)
    return np.maximum(linear("second", np.maximum(h, 0)), 0)


def _sites(x: np.ndarray) -> np.ndarray:
    start = TILES[0] * TILES[1]
    return x[:, start:start + VERTICES[0] * VERTICES[1]].reshape(-1, *VERTICES)


def _value(w: Weights, h: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-_linear(w, "value", h)[:, 0]))


def predict(w: Weights, x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of PolicyValue for Windows workers. Tested against torch."""
    sites = _sites(x)
    h = _trunk(w, x, sites)
    scores = sites @ w["site.weight"].T
    if "norm.weight" in w:
        context = _linear(w, "context", h).reshape(len(x), 2, -1)
        scores += sites @ context.transpose(0, 2, 1)
    logits = _linear(w, "policy", h)
    logits[:, 77:185] += scores.transpose(0, 2, 1).reshape(len(x), -1)
    logits[~mask] = -np.inf
    return logits, _value(w, h)


def predict_values(w: Weights, x: np.ndarray, *, skip_zeros: bool = False) -> np.ndarray:
    """The win values of ``predict`` without its policy.

    Leaves of one position share most of their zero inputs. Skipping those is faster for larger batches,
    but it can change the last bits of a value.
    """
    return _value(w, _trunk(w, x, _sites(x), skip_zeros=skip_zeros))


class Leaves:
    """``predict_values`` for leaves that differ in few inputs, as those of one search do. The last bits of a value can change."""

    def __init__(self, weights: Weights):
        from . import native
        self.weights, self.rows = weights, np.ascontiguousarray(weights["first.weight"].T)
        self.net = native.Net(weights) if native.Net.fits(weights) else None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.net:
            return self.net(x)
        # Larger batches than this no longer fit in a core's cache.
        return np.concatenate([self._some(x[i:i + 64]) for i in range(0, len(x), 64)])

    def _some(self, x: np.ndarray) -> np.ndarray:
        used, varied = np.flatnonzero(x[0]), np.flatnonzero((x != x[0]).any(0))
        first = (x.take(varied, 1) - x[0].take(varied)) @ self.rows.take(varied, 0)
        first += x[0].take(used) @ self.rows.take(used, 0) + self.weights["first.bias"]
        return _value(self.weights, _trunk(self.weights, x, _sites(x), first=first))


class Step(NamedTuple):
    x: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    vp: int


class Batch(NamedTuple):
    x: np.ndarray
    mask: np.ndarray
    action: np.ndarray
    logp: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


def gae(steps: list[Step], won: bool, final_vp: int, cfg: Config, bonus: float) -> np.ndarray:
    """One complete trajectory for a single seat, even across discards."""
    out = np.empty(len(steps), np.float32)
    advantage = next_value = 0.0
    for i in reversed(range(len(steps))):
        step = steps[i]
        reward = float(won and i == len(steps) - 1) + bonus * (final_vp - step.vp)
        delta = reward + cfg.gamma * next_value - step.value
        advantage = delta + cfg.gamma * cfg.gae_lambda * advantage
        out[i] = advantage
        next_value, final_vp = step.value, step.vp
    return out


@dataclass
class Table:
    game: Game
    seats: list[str | Opponent]
    history: list[list[Step]]


def new_table(cfg: Config, seed: int, past: bool, rng: np.random.Generator) -> Table:
    seats: list[str | Opponent] = []
    learner = rng.integers(4)
    for seat in range(4):
        u = rng.random()
        if seat == learner:
            seats.append("current")
        elif u < cfg.heuristic_prob:
            seats.append(baseline(HEURISTIC, seed + seat) if HEURISTIC else "current")
        elif past and u < cfg.heuristic_prob + cfg.past_prob:
            seats.append("past")
        else:
            seats.append("current")
    return Table(Game.new(4, seed=seed, max_turns=cfg.max_turns), seats, [[] for _ in seats])


def collect(cfg: Config, seed: int, current: Weights, past: Weights | None,
            bonus: float) -> tuple[Batch, int, int, int]:
    rng = np.random.default_rng(seed)
    tables = [new_table(cfg, seed + i, past is not None, rng) for i in range(cfg.games_per_worker)]
    pending = tables.copy()
    while pending:
        groups: dict[str, list[Table]] = {"current": [], "past": []}
        for table in pending:
            game = table.game
            while not game.is_over:
                moves = game.legal_actions()
                bot = table.seats[game.current_player]
                if len(moves) == 1:
                    game.step(moves[0])
                elif isinstance(bot, str):
                    groups[bot].append(table)
                    break
                else:
                    game.step(bot.act(game, moves))
        for role, group in groups.items():
            if not group:
                continue
            weights = current if role == "current" else past
            assert weights is not None
            x, mask = (np.stack(a) for a in zip(*(decision(t.game) for t in group)))
            logits, values = predict(weights, x, mask)
            logits -= logits.max(axis=1, keepdims=True)
            # Gumbel-max samples only supported indices, without CDF rounding.
            actions = (logits + rng.gumbel(size=logits.shape)).argmax(axis=1)
            logp = logits[np.arange(len(group)), actions] - np.log(np.exp(logits).sum(axis=1))
            for i, (table, action) in enumerate(zip(group, actions)):
                game = table.game
                seat = game.current_player
                if role == "current":
                    table.history[seat].append(Step(x[i], mask[i], int(action), float(logp[i]),
                                                    float(values[i]), game.state.victory_points(seat)))
                game.step(int(TO_ENGINE[seat, action]))
        pending = [t for t in pending if not t.game.is_over]

    steps: list[Step] = []
    advantages = []
    wins = draws = seats = 0
    for table in tables:
        game = table.game
        draws += int(game.winner is None)
        for p, trajectory in enumerate(table.history):
            if trajectory:
                seats += 1
                wins += int(game.winner == p)
                steps.extend(trajectory)
                advantages.append(gae(trajectory, game.winner == p, game.state.victory_points(p),
                                      cfg, bonus))
    adv = np.concatenate(advantages)
    obs, masks, actions, logps, values, _ = zip(*steps)
    return (Batch(np.stack(obs), np.stack(masks), np.asarray(actions, np.int64),
                  np.asarray(logps, np.float32), adv, adv + np.asarray(values, np.float32)),
            wins, seats, draws)
