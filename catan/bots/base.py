"""Policies for the engine's integer action vocabulary."""
from collections.abc import Sequence
from random import Random
from typing import Protocol

from catan.engine import Game


class Bot(Protocol):
    name: str

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        """Choose a legal ID using only the acting seat's public view and moves."""
        ...


class RandomBot:
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed
        self._rng = Random(seed)

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        return self._rng.choice(legal_actions)

    def for_game(self, seed: int) -> "RandomBot":
        """Give each arena entry an independent stream, preserving any user seed."""
        return RandomBot(Random(f"{self.seed}:{seed}").getrandbits(128))
