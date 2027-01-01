"""Private, spaced practice from a solo player's completed decision reviews."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from random import Random
import secrets
from typing import Annotated, Self

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import Field, OnErrorOmit, TypeAdapter, model_validator

from catan.engine import MAX_OFFERS, TRADE_ACTION_SPACE_SIZE, PublicView
from . import coach, habits, puzzle_api
from .history import Record
from .views import PRIVATE, PUBLIC, action_data, board_data

FILE = "review-mistakes.json"
LIMIT = 60
Action = Annotated[int, Field(ge=0, lt=TRADE_ACTION_SPACE_SIZE)]
Chance = Annotated[float, Field(ge=0, le=1)]


class Position(Record):
    view: PublicView
    legal: list[Action] = Field(min_length=2, max_length=TRADE_ACTION_SPACE_SIZE)
    played: Action
    better: Action
    chances: tuple[Chance, Chance]
    reason: str

    @model_validator(mode="after")
    def valid(self) -> Self:
        v = self.view
        if (v.player != v.current_player or v.num_players not in (2, 3, 4) or v.player not in range(v.num_players) or
                self.played == self.better or not {self.played, self.better} <= set(self.legal) or
                len(v.owners) != 54 or len(v.roads) != 72 or len(v.board.numbers) != 19 or
                len(v.resources) != 5 or len(v.trade_rates) != v.num_players):
            raise ValueError("Invalid practice position")
        return self


def position(view: PublicView, legal: list[int], item: dict) -> Position:
    played, better = item["moves"]
    return Position(view=view, legal=legal, played=played["id"], better=better["id"],
                    chances=(played["chance"], better["chance"]), reason=item["reason"])


class Saved(Record):
    owner: habits._key
    position: Position
    due: date | None
    right: int = Field(default=0, ge=0, le=3)

    @model_validator(mode="after")
    def valid_schedule(self) -> Self:
        if (self.due is None) != (self.right == 3):
            raise ValueError("Invalid practice schedule")
        return self

    def advance(self, day: date, correct: bool) -> None:
        self.right = self.right + 1 if correct else 0
        self.due = None if self.right == 3 else day + timedelta(days=(1, 3, 10)[self.right])


_id = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]
_records = TypeAdapter(dict[OnErrorOmit[_id], OnErrorOmit[Saved]])


def _read(directory: Path) -> dict[str, Saved]:
    return habits.read_records(directory / FILE, _records)


def _write(directory: Path, records: dict[str, Saved]) -> None:
    habits.write_records(directory / FILE, records, _records)


# Add and clear run under the same lock as habit recording and deletion.
def add(directory: Path, owner: str, positions: list[Position]) -> None:
    records = _read(directory)
    day = puzzle_api.today()
    for item in positions:
        records[secrets.token_hex(16)] = Saved(owner=owner, position=item, due=day)
    # JSON object order preserves insertion order within each group.
    keys = sorted((k for k, r in records.items() if r.owner == owner),
                  key=lambda k: records[k].due is not None)
    for key in keys[:-LIMIT]:
        del records[key]
    _write(directory, records)


def clear(directory: Path, owner: str) -> None:
    records = _read(directory)
    remaining = {k: r for k, r in records.items() if r.owner != owner}
    if len(remaining) != len(records):
        _write(directory, remaining)


def frame(p: Position) -> dict:
    """Build the usual puzzle frame directly from the original seat observation."""
    v = p.view
    state = {k: getattr(v, k) for k in (*PUBLIC, *PRIVATE)}
    # Use plain seat colors. The observation contains no opponent model details.
    seats = ["human"] * v.num_players
    return dict(**state, player=v.player, board=board_data(v.board), phase=v.phase.name,
                actions=[action_data(i, v) for i in p.legal],
                offers_left=MAX_OFFERS - len(v.offers) if v.player_trades else 0,
                offer=action_data(v.pending_offer, v) if v.pending_offer is not None else None,
                accepted=v.accepted, seats=seats, requested=seats, colors=list(range(4)),
                search=[False]*v.num_players, log=[], events=[], paused=True, delay_ms=0, rev=1,
                roll=None, trade_result=None)


def compare(p: Position, action: int) -> tuple[bool | None, list[float] | None]:
    from .game_review import clear_gain

    if action in (p.played, p.better):
        return action == p.better, None
    v = p.view
    policy = coach.advisor(v.num_players, v.player_trades)
    if policy.kind != "neural":
        return None, None
    scores = coach.paired(policy, v, [action, p.better], Random(), 20)
    return not clear_gain(scores[:, 1] - scores[:, 0]), scores.mean(axis=0).tolist()


def routes(directory: Path) -> APIRouter:
    api = APIRouter(prefix="/api/puzzles/mistakes")

    def lookup(records: dict[str, Saved], browser: str, key: str) -> Saved:
        item = records.get(key)
        if not item or item.owner != browser:
            raise HTTPException(404, "Unknown position")
        return item

    @api.get("")
    def menu(request: Request, response: Response) -> dict:
        browser = habits.owner(request, response)
        day = puzzle_api.today()
        with habits._lock:
            records = _read(directory)
        items = [dict(id=k, due=r.due, turn=r.position.view.turn,
                      phase=r.position.view.phase.name) for k, r in records.items()
                 if r.owner == browser]
        items.sort(key=lambda row: row["due"] or date.max)
        return dict(items=items, due=sum(1 for row in items if row["due"] and row["due"] <= day))

    @api.get("/{key}")
    def fetch(key: str, request: Request, response: Response) -> dict:
        browser = habits.owner(request, response)
        with habits._lock:
            item = lookup(_read(directory), browser, key)
        return dict(id=key, frame=frame(item.position), question="What would you do now?")

    @api.post("/{key}/answer")
    def answer(key: str, body: puzzle_api.Answer, request: Request, response: Response) -> dict:
        from .game_review import WORKER

        browser = habits.owner(request, response)
        with habits._lock:
            item = lookup(_read(directory), browser, key)
        p = item.position
        if body.action not in p.legal:
            raise HTTPException(422, "Move unavailable")
        day = puzzle_api.today()
        if item.due is None or item.due > day:
            raise HTTPException(409, "Position is not due")
        # Don't hold the file lock during a fresh comparison. Check again in case
        # another tab answered or deleted the position while Hard was working.
        if body.action in (p.played, p.better):
            correct, fresh = compare(p, body.action)
        else:
            correct, fresh = WORKER.submit(compare, p, body.action).result()
        with habits._lock:
            records = _read(directory)
            current = lookup(records, browser, key)
            if current.due != item.due:
                raise HTTPException(409, "Already answered")
            if correct is not None:
                current.advance(day, correct)
                _write(directory, records)
        return dict(played=p.played, best=p.better, chances=p.chances, explanation=p.reason,
                    correct=correct, fresh=fresh, due=current.due)

    @api.delete("/{key}")
    def remove(key: str, request: Request, response: Response) -> dict:
        browser = habits.owner(request, response)
        with habits._lock:
            records = _read(directory)
            lookup(records, browser, key)
            del records[key]
            _write(directory, records)
        return dict(removed=True)

    return api
