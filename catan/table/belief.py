"""Which hands the players may hold, given everything the whole table saw.

Every row of ``hands`` is one possible set of resource hands, and the bank holds the rest. Public events move the
same cards in every row. Thefts and hidden discards split rows. A theft between two rivals makes at most five of one.
"""
from __future__ import annotations

from itertools import product

import numpy as np

LIMIT = 600
Vector = list[int]


class Belief:
    def __init__(self, hands: np.ndarray, weights: np.ndarray, sampled: bool = False):
        self.hands, self.weights = hands, weights
        # Once rows are drawn or dropped at random, a missing row no longer proves that a hand is impossible.
        self.sampled = sampled

    @classmethod
    def empty(cls, seats: int) -> Belief:
        return cls(np.zeros((1, seats, 5), np.int16), np.ones(1))

    @classmethod
    def deal(cls, counts: Vector, known: dict[int, Vector], bank: Vector | None, rng: np.random.Generator) -> Belief:
        """Hands in a position entered midway: some known, the others drawn from the cards nobody has seen."""
        rest = np.full(5, 19) - sum((np.array(h) for h in known.values()), np.zeros(5, int))
        hidden = [s for s in range(len(counts)) if s not in known]
        if bank is not None:
            rest -= bank
            if min(rest) < 0 or rest.sum() != sum(counts[s] for s in hidden):
                raise ValueError("The bank and the hands do not add up to 19 cards of each resource")
        if min(rest) < 0 or rest.sum() < sum(counts[s] for s in hidden):
            raise ValueError("More cards in hands than there are in the game")
        rows = np.zeros((LIMIT if any(counts[s] for s in hidden) else 1, len(counts), 5), np.int16)
        for s, hand in known.items():
            rows[:, s] = hand
        for row in rows:
            left = rest.copy()
            for s in hidden:
                row[s] = rng.multivariate_hypergeometric(left, counts[s])
                left -= row[s]
        belief = cls(rows, np.full(len(rows), 1 / len(rows)), len(rows) > 1)
        belief._merge(rng)
        return belief

    def copy(self) -> Belief:
        return Belief(self.hands.copy(), self.weights.copy(), self.sampled)

    @property
    def bank(self) -> np.ndarray:
        return 19 - self.hands.sum(1)

    def best(self) -> np.ndarray:
        return self.hands[self.weights.argmax()]

    def totals(self) -> Vector:
        return self.best().sum(1).tolist()

    def chance(self, mask: np.ndarray) -> float:
        return float(self.weights[mask].sum())

    def affords(self, seat: int, cost: Vector) -> float:
        return self.chance((self.hands[:, seat] >= cost).all(1))

    def _merge(self, rng: np.random.Generator) -> None:
        rows, where = np.unique(self.hands.reshape(len(self.hands), -1), axis=0, return_inverse=True)
        weights = np.bincount(where.ravel(), self.weights, len(rows))
        if len(rows) > LIMIT:
            # Systematic resampling keeps every expectation unbiased.
            points = (np.arange(LIMIT) + rng.random()) / LIMIT
            picked = np.searchsorted(np.cumsum(weights) / weights.sum(), points).clip(max=len(rows) - 1)
            keep, copies = np.unique(picked, return_counts=True)
            rows, weights, self.sampled = rows[keep], copies.astype(float), True
        self.hands = rows.reshape(-1, *self.hands.shape[1:])
        self.weights = weights / weights.sum()

    def _keep(self, mask: np.ndarray) -> bool:
        if self.chance(mask) < 1e-9:
            return False
        self.hands, self.weights = self.hands[mask], self.weights[mask] / self.weights[mask].sum()
        return True

    def require(self, seat: int, cost: Vector, me: int, rng: np.random.Generator) -> None:
        """A seat showed these cards. Forget rows without them, or mend all rows if none has them."""
        if self._keep((self.hands[:, seat] >= cost).all(1)):
            return
        if seat == me:  # A miscounted own hand. The missing cards were there after all.
            self.hands[:, seat] = np.maximum(self.hands[:, seat], cost)
        else:
            for row in self.hands:
                self._mend(row, seat, cost, me, rng)
        self.sampled = True
        self._merge(rng)

    @staticmethod
    def _mend(row: np.ndarray, seat: int, cost: Vector, me: int, rng: np.random.Generator) -> None:
        for r in range(5):
            while row[seat, r] < cost[r]:
                spare = [q for q in range(5) if row[seat, q] > cost[q]]
                others = [s for s in range(len(row)) if s not in (seat, me) and row[s, r]]
                if spare:
                    q = int(rng.choice(spare))
                    row[seat, q] -= 1
                    if others and row[:, r].sum() >= 19:
                        s = int(rng.choice(others))
                        row[s, r] -= 1
                        row[s, q] += 1
                row[seat, r] += 1

    def move(self, seat: int, delta: Vector) -> None:
        self.hands[:, seat] += np.array(delta, np.int16)

    def produce(self, demand: np.ndarray) -> None:
        """Pay ``demand[seat, resource]``. If the bank runs short, only a sole claimant gets what is left."""
        bank = self.bank
        for r in np.flatnonzero(demand.sum(0)):
            claims, stock = demand[:, r], bank[:, r]
            if (claims > 0).sum() > 1:
                paid = np.where(stock[:, None] >= claims.sum(), claims, 0)
            else:
                paid = np.minimum(claims, stock[:, None])
            self.hands[:, :, r] += paid.astype(np.int16)

    def steal(self, thief: int, victim: int, card: int | None, rng: np.random.Generator) -> None:
        size = self.hands[:, victim].sum(1)
        rows, weights = [], []
        for r in range(5) if card is None else [card]:
            has = self.hands[:, victim, r] > 0
            hands = self.hands[has].copy()
            hands[:, victim, r] -= 1
            hands[:, thief, r] += 1
            rows.append(hands)
            weights.append(self.weights[has] * self.hands[has, victim, r] / size[has])
        self.hands, self.weights = np.concatenate(rows), np.concatenate(weights)
        self._merge(rng)

    def discard(self, seat: int, count: int, rng: np.random.Generator) -> None:
        """Cards that went back unseen: every choice counts by the number of ways to draw it."""
        from math import comb
        rows, weights = [], []
        options = [c for c in product(range(count + 1), repeat=5) if sum(c) == count]
        for lost in options:
            has = (self.hands[:, seat] >= lost).all(1)
            if not has.any():
                continue
            hands = self.hands[has].copy()
            ways = [np.prod([comb(int(n), k) for n, k in zip(hand, lost)]) / comb(int(hand.sum()), count)
                    for hand in hands[:, seat]]
            hands[:, seat] -= np.array(lost, np.int16)
            rows.append(hands)
            weights.append(self.weights[has] * ways)
        self.hands, self.weights = np.concatenate(rows), np.concatenate(weights)
        self._merge(rng)

    def monopoly(self, seat: int, resource: int, amounts: Vector | None, rng: np.random.Generator) -> None:
        if amounts is not None:
            for s, n in enumerate(amounts):
                if s != seat:
                    cost = [n if r == resource else 0 for r in range(5)]
                    self.require(s, cost, -1, rng)
            others = [s for s in range(len(amounts)) if s != seat]
            wanted = np.array([amounts[s] for s in others])
            if not self._keep((self.hands[:, others, resource] == wanted).all(1)):
                # Too many of that resource in every row. The surplus must be other cards.
                for row in self.hands:
                    for s, n in zip(others, wanted):
                        while row[s, resource] > n:
                            row[s, resource] -= 1
                            free = [r for r in range(5) if r != resource and row[:, r].sum() < 19]
                            row[s, int(rng.choice(free))] += 1
                self.sampled = True
        taken = self.hands[:, :, resource].sum(1)
        self.hands[:, :, resource] = 0
        self.hands[:, seat, resource] = taken
        self._merge(rng)

    def recount(self, seat: int, cards: Vector | None, total: int | None, rng: np.random.Generator) -> None:
        if cards is not None:
            if not self._keep((self.hands[:, seat] == cards).all(1)):
                self.hands[:, seat] = cards
        elif total is not None and not self._keep(self.hands[:, seat].sum(1) == total):
            for row in self.hands:
                while (size := row[seat].sum()) != total:
                    if size > total:
                        row[seat, rng.choice(5, p=row[seat] / size)] -= 1
                    else:
                        left = (19 - row.sum(0)).clip(min=0)
                        row[seat, rng.choice(5, p=left / left.sum())] += 1
            self.sampled = True
        self._merge(rng)

    def summary(self, seat: int) -> dict:
        hand = self.hands[:, seat]
        return dict(sure=hand.min(0).tolist(), most=hand.max(0).tolist(),
                    mean=[round(float(x), 2) for x in self.weights @ hand],
                    some=[round(self.chance(hand[:, r] > 0), 3) for r in range(5)])
