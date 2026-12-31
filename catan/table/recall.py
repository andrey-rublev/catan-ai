"""What the rivals probably hold, carried from one look at the screen to the next.

One picture shows how many cards everybody has and what the bank holds, not who has which. But rolls pay in public, and only the
player whose turn it is builds and trades with the bank. So each settled look starts from the hands that were possible before.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .belief import Belief

FRESH = .02  # Share of new guesses in each turn, because trades between rivals leave no trace in the counts.
ROWS = 300


@dataclass
class Table:
    """All cards at one look."""

    counts: list[int]
    bank: list[int]
    hand: list[int]  # The viewer's, who sits last.
    turn: int
    roll: tuple | None  # Which roll was the last one paid.


@dataclass
class Recall:
    table: Table | None = None
    belief: Belief | None = None
    _next: tuple[Table, Belief] | None = None

    def update(self, now: Table, fresh: Belief, demand: np.ndarray | None, spender: int, showed: tuple[int, list[int]] | None = None) -> Belief:
        """The possible hands at this look. ``fresh`` knows the counts alone, ``demand[seat, resource]`` is what a new roll pays.

        Cards fly over the screen, so a look only counts as the past once a second one agrees with it.
        """
        if self._next and self._next[0] == now:
            if self.table != now:
                self.table, self.belief = self._next
            belief = self.belief
        elif self.table == now:
            belief = self.belief
        else:
            belief = self._carry(now, fresh, demand if self.table and self.table.roll != now.roll else None, spender)
            self._next = now, belief
        if showed:  # Nobody can offer cards they do not hold.
            belief.require(*showed, len(now.counts) - 1, np.random.default_rng(sum(now.counts)))
        return belief

    def _carry(self, now: Table, fresh: Belief, demand: np.ndarray | None, spender: int) -> Belief:
        if self.belief is None or len(self.table.counts) != len(now.counts):
            return fresh
        rng = np.random.default_rng([*now.counts, *now.bank, now.turn])
        old = self.belief.copy()
        if len(old.hands) > ROWS:
            pick = rng.choice(len(old.hands), ROWS, p=old.weights)
            old = Belief(old.hands[pick], np.full(ROWS, 1 / ROWS), True)
        if demand is not None:
            old.produce(demand)
        hands, me = old.hands.astype(int), len(now.counts) - 1
        hands[:, me] = now.hand
        change = 19 - np.array(now.bank) - hands.sum(1)
        need = np.array(now.counts) - hands.sum(2)
        good = np.array([self._settle(*row, spender, me, rng) for row in zip(hands, change, need)])
        if old.weights[good].sum() < .02:
            return fresh
        rows, weights = hands[good], old.weights[good] / old.weights[good].sum()
        if self.table.turn != now.turn:
            few = rng.choice(len(fresh.hands), min(12, len(fresh.hands)), p=fresh.weights)
            rows = np.concatenate([rows, fresh.hands[few]])
            weights = np.r_[weights * (1 - FRESH), np.full(len(few), FRESH / len(few))]
        belief = Belief(rows.astype(np.int16), weights, True)
        belief._merge(rng)
        return belief

    @staticmethod
    def _settle(row: np.ndarray, change: np.ndarray, need: np.ndarray, spender: int, me: int, rng: np.random.Generator) -> bool:
        """Change one guess until it fits the counts and the bank. False: it cannot be right."""
        def one(where: np.ndarray, weights: np.ndarray) -> int:
            return int(where[0]) if len(where) == 1 else int(rng.choice(where, p=weights / weights.sum()))

        rivals = np.arange(me)
        for sign in (-1, 1):  # First what was paid, then what was received.
            for r in range(5):
                for _ in range(max(0, sign * change[r])):
                    able = rivals[(row[:me, r] > 0) | (sign > 0)]
                    if not len(able):
                        return False
                    wanting = able[sign * need[able] > 0]
                    if len(wanting):
                        seat = one(wanting, np.abs(need[wanting]).astype(float))
                    elif spender != me:
                        if spender not in able:
                            return False
                        seat = spender
                    else:
                        seat = one(able, row[able, r] + (sign > 0) * 1.)
                    row[seat, r] += sign
                    need[seat] -= sign
        while need[:me].any():  # A theft, or a trade between two rivals.
            giver, taker = int(need[:me].argmin()), int(need[:me].argmax())
            if need[giver] >= 0 or need[taker] <= 0 or not (size := row[giver].sum()):
                return False
            r = int(rng.choice(5, p=row[giver] / size))
            row[giver, r] -= 1
            row[taker, r] += 1
            need[giver] += 1
            need[taker] -= 1
        return not need.any()
