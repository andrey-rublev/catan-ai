"""Portable public replays. No tokens, hidden hands, random streams or raw action traces."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
from random import Random
import secrets
from threading import Lock
from time import sleep
from typing import Annotated, Callable, Iterator, Literal, TYPE_CHECKING, TypeVar

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from catan.engine import (ISLANDS, MAP_ACTION_SPACE_SIZE, TRADE_ACTION_SPACE_SIZE, Game, Phase, PublicView, State,
                          decode, make_board)

from .coach import advisor, network, reason, suggest
from .luck import dice_luck
from .policies import Seat
from .views import action_data, board_data, describe, turn_events

if TYPE_CHECKING:
    from .room import Room

Decision = tuple[list[PublicView], list[int], int]

Probability = Annotated[float, Field(ge=0, le=1)]
Text = Annotated[str, Field(max_length=240)]

_archive_lock = Lock()
_T = TypeVar("_T")


def _archive_io(operation: Callable[[], _T]) -> _T:
    """Windows can deny either open or replace during a concurrent access."""
    for delay in (0.01, 0.02, 0.04):
        try:
            with _archive_lock:
                return operation()
        except PermissionError:
            sleep(delay)  # External file holder. Let other games proceed.
    with _archive_lock:
        return operation()


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Tip(Record):
    id: int = Field(ge=0, lt=MAP_ACTION_SPACE_SIZE)
    kind: Text
    label: Text
    reason: Text
    a: int
    b: int
    chance: Probability | None

    @model_validator(mode="after")
    def check_action(self) -> Tip:
        kind, a, b = decode(self.id)
        if (self.kind, self.a, self.b) != (kind.name, a, b) or self.kind == "DISCARD":
            raise ValueError("Invalid public move")
        return self


class Advice(Record):
    source: Text
    candidates: list[Tip] = Field(max_length=3)


class Step(Record):
    turn: int
    current_player: int
    phase: Text
    owners: list[int]
    buildings: list[int]
    roads: list[int]
    robber: int = Field(ge=0)
    fog: list[int] = []
    visible_vp: list[int]
    dice_roll: int
    event: Text
    chances: list[Probability] | None = None
    coach: Advice | None = None


class Points(Record):
    settlements: int
    cities: int
    cards: int
    longest_road: int
    largest_army: int


class Award(Record):
    move: int
    title: Literal["longest_road", "largest_army"]
    holder: int | None


class Recap(Record):
    vp: list[Points]
    earned: list[Annotated[list[int], Field(min_length=5, max_length=5)]]
    rolls: list[int] = Field(min_length=11, max_length=11)
    awards: list[Award]


class Replay(Record):
    version: Literal[1] = 1
    date: Text
    seed: int
    separate_red: bool
    island: str | None = None
    # What was found under the clouds: tile, resource and number.
    land: dict[int, tuple[Annotated[int, Field(ge=-1, le=4)], Annotated[int, Field(ge=0, le=12)]]] = {}
    player_trades: bool
    seats: list[Seat] = Field(min_length=2, max_length=4)
    colors: list[int]
    scores: list[int]
    winner: int | None
    steps: list[Step] = Field(min_length=2, max_length=20000)
    recap: Recap | None = None

    @model_validator(mode="after")
    def validate_game(self) -> Replay:
        n = len(self.seats)
        if (sorted(self.colors) != list(range(4)) or len(self.scores) != n
                or self.winner is not None and self.winner not in range(n)
                or self.steps[-1].phase != "OVER"):
            raise ValueError("Invalid result")
        if self.island is not None and self.island not in ISLANDS:
            raise ValueError("Unknown island")
        board = make_board(self.island, 0)
        hidden, sites, edges = set(board.fog), len(board.vertex_xy), len(board.edge_vertices)
        moves = MAP_ACTION_SPACE_SIZE if self.island else TRADE_ACTION_SPACE_SIZE
        if not set(self.land) <= hidden:
            raise ValueError("Invalid land")
        if recap := self.recap:
            if (len(recap.earned) != n
                    or [sum(row.model_dump().values()) for row in recap.vp] != self.scores
                    or any(not 0 < a.move < len(self.steps)
                           or a.holder is not None and a.holder not in range(n)
                           for a in recap.awards)):
                raise ValueError("Invalid recap")
        for step in self.steps:
            if (step.phase not in Phase.__members__ or step.current_player not in range(n)
                    or len(step.visible_vp) != n
                    or len(step.owners) != sites or len(step.buildings) != sites or len(step.roads) != edges
                    or step.robber >= len(board.tile_xy) or not hidden - set(self.land) <= set(step.fog) <= hidden
                    or step.coach is not None and any(tip.id >= moves for tip in step.coach.candidates)
                    or step.chances is not None and len(step.chances) != n
                    or any(p < -1 or p >= n for p in step.owners + step.roads)):
                raise ValueError("Invalid step")
        return self

    def summary(self, code: str) -> dict:
        return dict(id=code, date=self.date, winner=self.winner, scores=self.scores,
                    colors=self.colors, turn=self.steps[-1].turn, moves=len(self.steps)-1)

    def save(self, directory: Path, code: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / f"{code}.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(self.model_dump_json(), encoding="utf-8")
        _archive_io(lambda: temp.replace(dest))


def initial_game(room: Room) -> Game:
    cfg = room.config
    n = len(cfg.seats)
    return Game(State(make_board(cfg.island, cfg.seed, separate_red=cfg.separate_red),
                      n, Random(room.entropy), 500, player_trades=cfg.player_trades))


def capture(room: Room) -> tuple[Replay, list[Decision]]:
    """Replay the completed game once. Keep analysis inputs in memory only."""
    cfg = room.config
    n = len(cfg.seats)
    game = initial_game(room)
    steps, decisions = [], []
    earned = [[0] * 5 for _ in range(n)]
    rolls = [0] * 11
    awards = []
    event = ""
    for move in [*room.history, None]:
        views = [game.state.public_view(p) for p in range(n)]
        v = views[game.current_player]
        steps.append(Step(turn=v.turn, current_player=v.current_player, phase=v.phase.name,
                          owners=list(v.owners), buildings=list(v.buildings), roads=list(v.roads),
                          robber=v.robber, fog=list(v.board.fog), visible_vp=list(v.visible_vp), dice_roll=v.dice_roll,
                          event=event))
        if move is None:
            break
        decisions.append((views, game.legal_actions(), move))
        game.step(move)
        after = game.state.public_view(v.player)
        event = describe(move, v, after)
        if decode(move).kind.name == "ROLL":
            rolls[after.dice_roll - 2] += 1
            for effect in turn_events(move, v, after)[1:]:
                earned[effect["player"]][effect["resource"]] += effect["count"]
        for title in ("longest_road", "largest_army"):
            holder = getattr(after, title)
            if holder != getattr(v, title):
                awards.append(Award(move=len(steps), title=title, holder=holder))
    points = []
    for p, view in enumerate(views):
        pieces = [b for b, owner in zip(view.buildings, view.owners) if owner == p]
        points.append(Points(settlements=pieces.count(1), cities=2 * pieces.count(2),
                             cards=view.my_vp - view.visible_vp[p],
                             longest_road=2 * (view.longest_road == p),
                             largest_army=2 * (view.largest_army == p)))
    last = views[0].board
    land = {t: (last.resources[t], last.numbers[t]) for t in initial_game(room).state.board.fog if t not in last.fog}
    replay = Replay(island=cfg.island, land=land, date=datetime.now(timezone.utc).isoformat(), seed=cfg.seed,
                    recap=Recap(vp=points, earned=earned, rolls=rolls, awards=awards),
                    seats=room.message(None)["seats"], colors=cfg.colors,
                    separate_red=cfg.separate_red, player_trades=cfg.player_trades,
                    steps=steps, scores=[view.my_vp for view in views], winner=game.winner)
    return replay, decisions


def analyze(replay: Replay, decisions: list[Decision], directory: Path, code: str, path: str | None) -> None:
    n = len(replay.seats)
    policy = advisor(n, replay.player_trades, path, replay.island)
    if policy.kind == "neural":
        for start in range(0, len(decisions), 64):
            batch = [v for views, _, _ in decisions[start:start+64] for v in views]
            values = network(policy, batch)[1].reshape(-1, n)
            for step, row in zip(replay.steps[start:], values):
                step.chances = [round(float(x), 5) for x in row]
        replay.steps[-1].chances = [float(i == replay.winner) for i in range(n)]
        replay.save(directory, code)
    for step, (views, legal, move) in zip(replay.steps, decisions):
        v = views[step.current_player]
        # Publish alternatives only for the type of build actually purchased,
        # robber locations, or actions already demonstrated publicly.
        kind = decode(move).kind.name
        if kind == "DISCARD":
            continue
        known = {"ROLL", "END_TURN", "DECLINE", "CANCEL", "CONFIRM"}
        if kind.startswith("BUILD_") or kind == "MOVE_ROBBER":
            known.add(kind)
        public = [i for i in legal if i == move or decode(i).kind.name in known]
        if len(public) == 1:
            tip = dict(**action_data(move, v), reason=reason(v, move), chance=step.chances[v.player]
                       if step.chances is not None else None)
            step.coach = Advice(source="Move review", candidates=[Tip(**tip)])
        else:
            step.coach = Advice.model_validate(suggest(v, public, policy))
    replay.save(directory, code)


def archives(directory: Path) -> Iterator[tuple[str, Replay]]:
    for path in directory.glob("????????.json"):
        try:
            yield path.stem, Replay.model_validate_json(_archive_io(path.read_bytes))
        except (ValidationError, OSError):
            logging.warning("Skipping unreadable replay %s", path.name)


def routes(directory: Path, pending: dict[str, asyncio.Task]) -> APIRouter:
    api = APIRouter(prefix="/api/history")

    def load(code: str) -> tuple[Replay, bytes]:
        if len(code) != 8 or set(code) - set("0123456789ABCDEF"):
            raise HTTPException(404, "Replay not found")
        path = directory / f"{code}.json"
        try:
            raw = _archive_io(path.read_bytes)
            return Replay.model_validate_json(raw), raw
        except FileNotFoundError:
            raise HTTPException(404, "Replay not found")
        except (ValidationError, OSError):
            raise HTTPException(422, "Unreadable replay")

    @api.get("")
    def games() -> list[dict]:
        items = [replay.summary(code) for code, replay in archives(directory)]
        return sorted(items, key=lambda item: item["date"], reverse=True)

    @api.post("/import")
    def upload(data: Replay) -> dict:
        code = secrets.token_hex(4).upper()
        data.save(directory, code)
        return data.summary(code)

    @api.get("/{code}/export")
    async def download(code: str) -> Response:
        if task := pending.get(code):
            await asyncio.shield(task)
        # Send the validated snapshot without reopening the file during transfer.
        _, raw = await asyncio.to_thread(load, code)
        return Response(raw, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="Catan-AI-{code}.json"',
        })

    @api.get("/{code}")
    def read(code: str) -> dict:
        analyzing = code in pending
        data, _ = load(code)
        board = make_board(data.island, data.seed, separate_red=data.separate_red)
        if data.land:
            board = board.reveal(data.land)
        return dict(**data.model_dump(), id=code, board=board_data(board), pending=analyzing,
                    luck=dice_luck(data.steps, board))

    return api
