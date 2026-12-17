"""Keep the RL extra usable before the optional bots package is installed."""
from inspect import signature
from random import Random
from typing import Protocol

from catan.engine import Game

try:
    from catan import bots
except ImportError as exc:
    if exc.name != "catan":
        raise
    bots = None


class Opponent(Protocol):
    def act(self, game: Game, legal_actions: list[int]) -> int: ...


class Uniform:
    def __init__(self, seed: int):
        self.rng = Random(seed)

    def act(self, game: Game, legal_actions: list[int]) -> int:
        return self.rng.choice(legal_actions)


RANDOM = getattr(bots, "RandomBot", Uniform)
HEURISTIC = getattr(bots, "HeuristicBot", None)


def baseline(kind: type, seed: int) -> Opponent:
    return kind(seed=seed) if "seed" in signature(kind).parameters else kind()
