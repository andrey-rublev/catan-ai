"""Private summaries of completed solo reviews, independent of public replays."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from math import sqrt
from pathlib import Path
import secrets
from statistics import mean, variance
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal, TypeVar

from fastapi import APIRouter, Request, Response, WebSocket
from pydantic import Field, OnErrorOmit, TypeAdapter, ValidationError

from .history import Record, _archive_io
from .profile import LEVELS, opponent_level
from .room import Room

if TYPE_CHECKING:
    from .mistakes import Position

T = TypeVar("T", bound=Record)
COOKIE = "tidehold_habits"
FILE = "review-habits.json"
_lock = Lock()


class Lesson(Record):
    kind: Literal["opening", "road", "settlement", "city", "card", "robber",
                  "bank_trade", "player_trade", "discard", "end_turn"]
    loss: float = Field(gt=0, le=1)


class Review(Record):
    owner: str = Field(pattern="^[a-f0-9]{64}$")
    date: datetime
    level: Literal["Easy", "Medium", "Hard", "Expert"]
    compared: int = Field(ge=0)
    matched: int = Field(ge=0)
    items: list[Lesson] = Field(max_length=5)


# A single damaged record should not hide the other browsers' reviews.
_key = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
_records = TypeAdapter(dict[OnErrorOmit[_key], OnErrorOmit[Review]])


def kind(phase: str, played: str) -> str:
    if phase in ("SETUP_ROAD", "SETUP_SETTLEMENT"):
        return "opening"
    # Rolling instead of playing a development card is a card timing decision.
    if played == "ROLL" or played == "BUY_DEV" or played.startswith("PLAY_"):
        return "card"
    if played in ("OFFER", "ACCEPT", "DECLINE", "CONFIRM", "CANCEL"):
        return "player_trade"
    return {"BUILD_ROAD": "road", "BUILD_SETTLEMENT": "settlement", "BUILD_CITY": "city",
            "TRADE": "bank_trade", "MOVE_ROBBER": "robber", "DISCARD": "discard",
            "END_TURN": "end_turn"}[played]


def _trend(losses: list[float]) -> str:
    half = len(losses) // 2
    if half >= 3:
        early, late = losses[:half], losses[-half:]
        change = mean(late) - mean(early)
        error = sqrt((variance(early) + variance(late)) / half)
        if abs(change) > max(3 * error, 1e-12):
            return "better" if change < 0 else "worse"
    return "unclear"


def summary(records: list[Review]) -> dict:
    recent = records[-20:]
    totals: dict[str, list[float]] = {}
    for index, game in enumerate(recent):
        for item in game.items:
            totals.setdefault(item.kind, [0.] * len(recent))[index] += item.loss
    rows = []
    for name, losses in totals.items():
        games = sum(x > 0 for x in losses)
        if games >= 3:
            rows.append(dict(kind=name, games=games, points=100 * mean(losses),
                             trend=_trend(losses)))
    return dict(games=len(recent), rows=sorted(rows, key=lambda row: -row["points"]))


def read_records(path: Path, adapter: TypeAdapter[dict[str, T]]) -> dict[str, T]:
    try:
        return adapter.validate_json(_archive_io(path.read_bytes))
    except (FileNotFoundError, ValidationError):
        return {}


def write_records(path: Path, records: dict[str, T], adapter: TypeAdapter[dict[str, T]]) -> None:
    if not records:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        temp.write_bytes(adapter.dump_json(records))
        _archive_io(lambda: temp.replace(path))
    finally:
        temp.unlink(missing_ok=True)


def _read(path: Path) -> dict[str, Review]:
    return read_records(path, _records)


def _write(path: Path, records: dict[str, Review]) -> None:
    write_records(path, records, _records)


def _digest(key: str) -> str:
    return sha256(key.encode()).hexdigest()


def owner(request: Request | WebSocket, response: Response) -> str:
    # A separate browser credential. Never authorize with a room code or seat number.
    key = request.cookies.get(COOKIE) or secrets.token_urlsafe(32)
    response.set_cookie(COOKIE, key, max_age=34560000, path="/api", httponly=True,
                        samesite="strict", secure=request.url.scheme in ("https", "wss"))
    response.headers["Cache-Control"] = "private, no-store"
    return _digest(key)


def eligible(room: Room) -> bool:
    # Imported replays have no room or authenticated local review.
    return not room.config.remote and room.config.seats.count("human") == 1


def record(directory: Path, browser: str, room: Room, token: str, frame: dict,
           positions: list[Position] | None = None) -> None:
    from . import mistakes

    if not eligible(room):
        return
    path = directory / FILE
    # The random solo seat token survives save/reload. Its fingerprint is unrelated
    # to the public archive ID and cannot be used to enter a room.
    key = _digest(token)
    with _lock:
        records = _read(path)
        if key in records:
            return
        level = opponent_level(p.kind for p in room.policies.values())
        records[key] = Review(
            owner=browser, date=datetime.now(timezone.utc), level=LEVELS[level],
            compared=frame["compared"], matched=frame["matched"],
            items=[Lesson(kind=item["kind"], loss=item["gap"]) for item in frame["items"]],
        )
        _write(path, records)
        if positions:
            mistakes.add(directory, browser, positions)


def routes(directory: Path) -> APIRouter:
    api = APIRouter(prefix="/api/profile/habits")
    path = directory / FILE

    @api.get("")
    def habits(request: Request, response: Response) -> dict:
        browser = owner(request, response)
        with _lock:
            records = _read(path)
        return summary([r for r in records.values() if r.owner == browser])

    @api.delete("")
    def clear(request: Request, response: Response) -> dict:
        from . import mistakes

        browser = owner(request, response)
        with _lock:
            mistakes.clear(directory, browser)
            records = _read(path)
            remaining = {k: r for k, r in records.items() if r.owner != browser}
            if len(remaining) != len(records):
                _write(path, remaining)
        return summary([])

    return api
