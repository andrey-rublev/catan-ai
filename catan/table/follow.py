"""What one picture cannot tell: whether the player has rolled, and what a 7 or a knight still asks for.

A watch sees every picture of one shared window in turn. It remembers how the turn began and compares.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

Dice = tuple[int, int] | None


@dataclass
class Base:
    """The table at the first clear picture of a turn."""

    cards: int
    pieces: int
    devs: int
    knights: int


@dataclass
class Watch:
    turns: int = 0
    player: str | None = None
    opening: bool = False
    rolled: bool | None = None  # None: the watch began in the middle of this turn.
    roll: Dice = None  # What was rolled this turn, if that was seen.
    islands: Counter = field(default_factory=Counter)
    _last: Dice = None  # The dice in the latest picture, and in how many in a row.
    _same: int = 0
    _settled: Dice = None  # The last dice that stood still.
    _before: Dice = None  # Those when the turn began.
    _gap: bool = False  # The dice were away for a while during this turn.
    _base: Base | None = None
    _robber: int | None = None
    _owing: bool = False  # A 7 or a knight still asks for the robber.
    _moved: tuple[int, Dice] | None = None  # The turn and the dice when the robber last moved.
    _moves: int = 0
    _knights: int = 0
    _played: dict[str, int] = field(default_factory=dict)  # Knights each player had when last seen.
    _said: bool = False  # The viewer's word that they have not rolled was taken.
    _discard: int | None = None  # The viewer's cards when a 7 was rolled, if that is too many.

    def dice(self, dice: Dice) -> None:
        """Dice tumble, so only believe two equal pictures."""
        self._same = self._same + 1 if dice == self._last else 1
        self._last = dice
        if self._same < 2:
            return
        if dice is None:
            self._gap = True
            return
        # The dice change once in a turn. If they do, that was the roll, whatever was believed before.
        if self._settled not in (None, dice) or self.rolled is False and (self._gap or dice != self._before):
            self.rolled, self.roll = True, dice
            self._owing = sum(dice) == 7 and self._moved != (self.turns, dice)  # It may have moved while the dice settled.
        self._settled, self._gap = dice, False

    def turn(self, player: str, opening: bool = False, follows: bool = True) -> None:
        """Whose turn it is. ``follows``: the last player seen sits right before this one."""
        if self.player is None:
            self.player, self.opening = player, opening
        elif (player, opening) != (self.player, self.opening):
            self.turns += 1
            # If an earlier roll was missed, new dice in this picture can be that one or this player's: nobody knows.
            missed = not (self.rolled and follows) and self._last not in (None, self._settled)
            if missed:
                self._settled = self._last
            self.player, self.opening, self.rolled, self.roll = player, opening, None if missed else False, None
            self._before, self._gap = self._settled, self._last is None and self._same > 1
            self._base, self._moves, self._knights, self._discard = None, 0, 0, None
            self._owing = False
            self._said = False

    def say(self, rolled: bool | None) -> None:
        """The viewer's own word, repeated with every picture until something happens. None: they say nothing."""
        if rolled:
            self.rolled = True
        elif rolled is False and not self._said:
            self.rolled, self.roll, self._before, self._gap = False, None, self._settled, False
        self._said = rolled is False

    def table(self, cards: list[int], pieces: int, devs: int, knights: dict[str, int], robber: int) -> None:
        """A clear picture: all cards on hands, the player's pieces and development cards, everyone's knights that could be read,
        and the robber."""
        seen = knights.get(self.player, self._played.get(self.player, 0))
        now = Base(sum(cards), pieces, devs, seen)
        if self._base is None:  # A knight can be played before the first clear picture of the turn.
            self._base = Base(now.cards, pieces, devs, min(seen, self._played.get(self.player, seen)))
        base = self._base
        self._played.update(knights)
        if (played := max(0, seen - base.knights)) > self._knights:
            self._owing = True
        self._knights = played
        if self._robber is not None and robber != self._robber:  # Nothing goes on before the robber has moved.
            self._moves, self._owing, self._moved, self._discard = self._moves + 1, False, (self.turns, self._last), 0
        self._robber = robber
        # New cards, pieces or development cards only come after the roll. Cards played before it leave fewer behind.
        if not self.rolled and (pieces > base.pieces or devs > base.devs or now.cards > base.cards and devs == base.devs):
            self.rolled = True
        if self.roll and sum(self.roll) == 7 and self._discard is None:
            self._discard = cards[-1] if cards[-1] > 7 else 0
        elif self._discard and cards[-1] <= self._discard - self._discard // 2:
            self._discard = 0

    @property
    def robber(self) -> bool:
        """The player still has to move the robber."""
        return self._owing

    @property
    def discard(self) -> bool:
        return bool(self._discard)

    @property
    def moment(self) -> str:
        """Changes when something happened that ends what the viewer said by hand."""
        return f"{self.turns}.{self._moves}.{self._knights}.{int(self.discard)}.{self.roll}"

    def island(self, seen: dict) -> dict:
        """The island as it looked in most pictures, unless this is another one. Cards and pieces can hide a number."""
        now = tuple(seen["resources"]), tuple(seen["numbers"]), tuple(sorted(seen["harbors"].items()))

        def apart(other: tuple) -> int:
            return (sum(a != b for a, b in zip(now[0], other[0])) + sum(a != b for a, b in zip(now[1], other[1]))
                    + len(set(now[2]) ^ set(other[2])))

        if self.islands and apart(self.islands.most_common(1)[0][0]) > 8:
            fresh = Watch()
            fresh._last, fresh._same, fresh._settled = self._last, self._same, self._settled
            fresh.turns = self.turns + 1
            self.__dict__.update(fresh.__dict__)
        if 0 not in (n for n, r in zip(now[1], now[0]) if r >= 0) and len(now[2]) == 9:
            self.islands[now] += 1
        best = self.islands.most_common(1)
        if not best or best[0][1] < 2:
            return seen
        resources, numbers, harbors = best[0][0]
        return dict(seen, resources=list(resources), numbers=list(numbers), harbors=dict(harbors))
