"""What one picture cannot tell: whether the player has rolled, and what a 7 or a knight still asks for.

A watch sees every picture of one shared window in turn. It remembers how the turn began and compares.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .recall import Recall

Dice = tuple[int, int] | None
Swap = tuple[tuple[int, ...], tuple[int, ...]]  # Cards given and cards wanted.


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
    offers: list[Swap] = field(default_factory=list)  # What the viewer offered this turn and nobody has taken.
    recall: Recall = field(default_factory=Recall)
    card_played: bool = False  # A development card was played this turn. Only one is allowed.
    _hand: tuple[int, ...] | None = None
    _taken: Swap | None = None  # Somebody took this offer, and the log may still show it.
    _entry: tuple[int, ...] | None = None  # The viewer's word on their development cards, and their knights at that time.
    _entry_knights: int = 0
    _held: list[int] | None = None  # What they held when their turn began.
    _devs: int = 0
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
            self.offers, self.card_played, self._held = [], False, None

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
        fewer = self._base is not None and devs < self._devs
        if self._base is None:  # A knight can be played before the first clear picture of the turn.
            self._base = Base(now.cards, pieces, devs, min(seen, self._played.get(self.player, seen)))
        base = self._base
        self._played.update(knights)
        self._devs = devs
        if (played := max(0, seen - base.knights)) > self._knights:
            self._owing = True
        self._knights = played
        self.card_played |= fewer or played > 0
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

    def refuse(self, give: list[int], take: list[int]) -> None:
        """The viewer made this offer. Until their cards show that somebody took it, nobody has."""
        if (swap := (tuple(give), tuple(take))) not in self.offers:
            self.offers.append(swap)

    def logged(self, swap: Swap | None) -> None:
        """The viewer's own offer, if that is the newest line of the log."""
        if swap is None:
            self._taken = None
        elif (swap := (tuple(swap[0]), tuple(swap[1]))) != self._taken:
            self.refuse(*swap)

    def cards(self, hand: list[int]) -> None:
        """The viewer's cards. If they changed the way an offer said, somebody took it."""
        old, self._hand = self._hand, tuple(hand)
        if old and old != self._hand:
            for swap in self.offers:
                if tuple(h - g + t for h, g, t in zip(old, *swap)) == self._hand:
                    self.offers.remove(swap)
                    self._taken = swap
                    break

    def held(self, said: list[int] | None, count: int, knights: int, playing: bool) -> tuple[list[int], list[int]]:
        """The viewer's development cards as far as they are known, and those of them that are new this turn.

        ``said`` is what the viewer entered, perhaps before they played or bought one.
        """
        entry = tuple(said or [0] * 5)
        if entry != self._entry:
            self._entry, self._entry_knights = entry, knights
        known = list(entry)
        if sum(known) > count:
            known[0] -= min(known[0], sum(known) - count, max(0, knights - self._entry_knights))
        others = [k for k in (1, 2, 3) if known[k]]
        if sum(known) == count + 1 and len(others) == 1 and knights == self._entry_knights:
            known[others[0]] -= 1  # Points are never played, and a knight would lie on the table.
        if sum(known) > count:
            return [0] * 5, [0] * 5
        bought = max(0, count - self._base.devs + self.card_played) if playing and self._base else 0
        if playing and self._held is None and not bought and sum(known) == count:
            self._held = known.copy()
        if not bought:
            return known, [0] * 5
        # Without a look at the cards before the purchase, any of them may be the new one.
        return known, [max(0, k - h) if self._held else min(bought, k) for k, h in zip(known, self._held or [0] * 5)]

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
