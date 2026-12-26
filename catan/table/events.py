"""What can happen at a real table, as typed events from a person, a camera or a microphone."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
CARDS = ("knight", "road building", "year of plenty", "monopoly", "victory point")
SURE = .85  # Reports below this confidence ask first.
Kind = Literal[
    "roll", "road", "settlement", "city", "buy", "knight", "road_building", "plenty", "monopoly", "robber",
    "discard", "trade", "bank", "offer", "accept", "decline", "end", "recount", "win",
]
Source = Literal["manual", "camera", "voice"]


class Event(BaseModel):
    """One fact. Unset fields are unknown, and the tracker asks for those it cannot do without."""

    kind: Kind
    seat: int | None = Field(default=None, ge=0, le=3)  # Who acts. Unset means whoever's turn it is.
    site: int | None = Field(default=None, ge=0, le=71)  # A corner for buildings, an edge for roads.
    tile: int | None = Field(default=None, ge=0, le=18)
    victim: int | None = Field(default=None, ge=-1, le=3)  # -1 says that nobody was robbed.
    partner: int | None = Field(default=None, ge=0, le=3)
    total: int | None = Field(default=None, ge=0, le=95)  # Dice total, or the size of a counted hand.
    dice: tuple[int, int] | None = None
    give: list[int] | None = None
    take: list[int] | None = None
    cards: list[int] | None = None
    amounts: list[int] | None = None  # Cards each seat lost to a monopoly.
    resource: int | None = Field(default=None, ge=0, le=4)
    card: int | None = Field(default=None, ge=0, le=4)  # A stolen resource or a drawn development card.
    source: Source = "manual"
    confidence: float = Field(default=1., ge=0, le=1)
    heard: str | None = Field(default=None, max_length=300)
    also: list[Source] = []  # Other sources that reported the same thing.
    typed: bool = False  # A person typed the sentence, so it counts like an entry by hand.
    forced: bool = False  # A person confirmed it although the rules disagreed.
    implied: bool = False  # Nobody reported it, but the next event needs it.
    time: float = 0.

    @property
    def by_hand(self) -> bool:
        return self.source == "manual" or self.typed

    @field_validator("give", "take", "cards")
    @classmethod
    def bundle(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and (len(value) != 5 or min(value) < 0 or max(value) > 19):
            raise ValueError("Expected five card counts")
        return value

    @field_validator("dice")
    @classmethod
    def faces(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and not all(1 <= n <= 6 for n in value):
            raise ValueError("Dice show one to six")
        return value


Status = Literal["ok", "doubt", "needs", "impossible"]


@dataclass
class Verdict:
    """The rules' opinion of an event.

    ok: apply it. doubt: ask first. needs: ``field`` is missing. impossible: it cannot be recorded as it stands.
    """

    status: Status
    event: Event
    reason: str = ""
    field: str = ""
    options: list[int] = dataclasses.field(default_factory=list)
    chance: float = 1.  # How likely the hidden cards allow it.
    implied: list[Event] = dataclasses.field(default_factory=list)  # Recorded first.


def bundle_text(cards: list[int] | None) -> str:
    return ", ".join(f"{n} {RESOURCES[r]}" for r, n in enumerate(cards or []) if n) or "nothing"
