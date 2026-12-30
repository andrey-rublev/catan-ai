from __future__ import annotations

import asyncio
import json
import logging
import secrets
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from typing import Any, Awaitable, Callable

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, model_validator

from catan.engine import ISLANDS, ActionType, Game, State, decode, make_board

from .history import _archive_io
from .policies import Policy, Seat, TRAINED
from .views import describe, snapshot, turn_events


# Moves that show the player nothing new: no dice, no card from the deck or a hand, no reply from another player.
REVERSIBLE = {ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY, ActionType.BUILD_ROAD, ActionType.TRADE,
              ActionType.PLAY_KNIGHT, ActionType.PLAY_ROAD_BUILDING, ActionType.PLAY_YEAR_OF_PLENTY,
              ActionType.DISCARD}


class Config(BaseModel):
    seats: list[Seat] = Field(min_length=2, max_length=4)
    remote: list[int] = []
    seed: int | None = None
    separate_red: bool = True
    island: str | None = None
    delay_ms: int = Field(default=1100, ge=0, le=5000)
    checkpoint: str | None = None
    player_trades: bool = True
    colors: list[int] = [0, 1, 2, 3]

    @model_validator(mode="after")
    def validate_seats(self) -> Config:
        humans = {i for i, s in enumerate(self.seats) if s == "human"}
        if not set(self.remote) <= humans or (humans and not humans.difference(self.remote)):
            raise ValueError("A human host must keep a local seat")
        if sorted(self.colors) != list(range(4)):
            raise ValueError("Choose four unique colors")
        if self.island is not None and self.island not in ISLANDS:
            raise ValueError("Unknown island")
        return self


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Room:
    def __init__(self, config: Config, code: str, entropy: int):
        self.config, self.code, self.entropy = config, code, entropy
        board = make_board(config.island, config.seed, separate_red=config.separate_red)
        self.game = Game(State(board, len(config.seats), Random(entropy), 500,
                               player_trades=config.player_trades))
        # The trained networks only know the standard island with four players.
        untrained = config.island is not None or len(config.seats) != 4
        self.policies = {i: Policy("heuristic" if k in TRAINED and untrained else k,
                                  config.checkpoint, trades=config.player_trades)
                         for i, k in enumerate(config.seats)
                         if k != "human"}
        self.spectator = len(self.policies) == len(config.seats)
        self.tokens = {secrets.token_urlsafe(24): i for i, k in enumerate(config.seats)
                       if k == "human" and i not in config.remote}
        if self.spectator:
            self.tokens[secrets.token_urlsafe(24)] = None
        self.invites = {secrets.token_hex(5).upper(): i for i in config.remote}
        self.clients: dict[WebSocket, int | None] = {}
        self.log: list[tuple[int, str]] = []
        self.history: list[int] = []
        self.solo = config.seats.count("human") == 1
        # What each move that can still be taken back replaced: the game, its events and its last roll.
        self.earlier: list[tuple[Game, list[dict[str, Any]], dict[str, Any] | None]] = []
        self.undone = 0
        self.took_back = False
        self.reviews: dict[int, dict] = {}
        self.thinking = False
        self.roll: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.trade_result: str | None = None
        self.paused = self.spectator
        self.played = _now()
        self.lock = asyncio.Lock()
        self.worker: asyncio.Task | None = None
        self.wake = asyncio.Event()
        self.on_finish: Callable[[Room], Awaitable[None]] | None = None

    @property
    def rev(self) -> int:
        """Grows with every change, so a taken-back position is never mistaken for a new one."""
        return len(self.history) + 2 * self.undone

    def advance(self, move: int) -> None:
        seat = self.game.current_player
        kind = decode(move).kind
        earlier = None
        if self.solo and seat not in self.policies and kind in REVERSIBLE:
            earlier = self.game.clone(), self.events, self.roll
        before = self.game.state.public_view(seat)
        self.game.step(move)
        after = self.game.state.public_view(seat)
        self.history.append(move)
        self.events = turn_events(move, before, after)
        self.log.append((seat, describe(move, before, after)))
        self.took_back = False
        found = before.board is not after.board  # Land that was hidden can't be hidden again.
        if earlier and not found and self.game.current_player == seat and not self.game.is_over:
            self.earlier.append(earlier)
        else:
            self.earlier.clear()
        self.trade_result = None
        if before.pending_offer is not None and after.pending_offer is None:
            self.trade_result = kind.name
        if kind == ActionType.ROLL:
            self.roll = dict(rev=self.rev, total=after.dice_roll,
                             gains=[a-b for a, b in zip(after.resource_counts, before.resource_counts)])

    def take_back(self) -> None:
        """Undo the solo player's last move, as long as it showed them nothing and nobody has moved since."""
        if not self.earlier:
            raise ValueError
        self.game, self.events, self.roll = self.earlier.pop()
        self.history.pop()
        self.log.pop()
        self.undone += 1
        self.took_back, self.trade_result = True, None

    @property
    def forced(self) -> bool:
        """Whether a person is asked about a trade that they don't have the cards for. The room then declines for them."""
        game = self.game
        return (game.state.pending_offer is not None and not game.is_over and game.current_player not in self.policies
                and [decode(i).kind for i in game.legal_actions()] == [ActionType.DECLINE])

    def message(self, seat: int | None) -> dict[str, Any]:
        data = snapshot(self.game, seat)
        data.update(rev=self.rev, log=self.log[-80:], roll=self.roll,
                    can_take_back=bool(self.earlier), took_back=self.took_back,
                    trade_result=self.trade_result, events=self.events, forced=self.forced,
                    colors=self.config.colors, paused=self.paused, delay_ms=self.config.delay_ms,
                    seats=[self.policies[i].kind if i in self.policies else "human"
                           for i in range(len(self.config.seats))],
                    backends=[self.policies[i].backend if i in self.policies else None
                              for i in range(len(self.config.seats))],
                    search=[self.policies[i].search
                            if i in self.policies else False for i in range(len(self.config.seats))],
                    requested=self.config.seats)
        return data

    def summary(self) -> dict[str, Any]:
        """What the lobby shows about this game. Public facts only."""
        state = self.game.state
        return dict(played=self.played, moves=len(self.history), turn=state.turn, over=self.game.is_over,
                    seats=self.config.seats, colors=self.config.colors,
                    points=[state.visible_vp(p) for p in range(state.num_players)])

    async def send(self, ws: WebSocket) -> None:
        if ws not in self.clients:
            return
        try:
            await asyncio.wait_for(ws.send_json(self.message(self.clients[ws])), 4)
        except (WebSocketDisconnect, RuntimeError, TimeoutError, OSError):
            self.clients.pop(ws, None)

    async def publish(self, directory: Path | None) -> None:
        self.played = _now()
        if directory:
            try:
                await asyncio.to_thread(self.save, directory)
            except OSError:
                logging.exception("Could not save game")
        if self.game.is_over and self.on_finish:
            await self.on_finish(self)
            self.on_finish = None
        await asyncio.gather(*(self.send(ws) for ws in self.clients))
        self.wake.set()

    async def bots(self, directory: Path | None) -> None:
        while self.clients and not self.game.is_over:
            self.wake.clear()
            if self.paused or (self.game.current_player not in self.policies and not self.forced):
                await self.wake.wait()
                continue
            try:
                delay = self.config.delay_ms
                if not self.spectator and self.game.state.pending_offer is not None:
                    delay = min(delay, 150)
                await asyncio.wait_for(self.wake.wait(), delay / 1000)
                continue
            except TimeoutError:
                pass
            async with self.lock:
                if self.clients and not self.paused and (self.game.current_player in self.policies or self.forced):
                    if self.forced:
                        self.advance(self.game.legal_actions()[0])
                    else:
                        await self.bot_move()
                    await self.publish(directory)

    async def bot_move(self) -> None:
        policy = self.policies[self.game.current_player]
        self.thinking = True
        try:
            self.advance(await asyncio.to_thread(policy.choose, self.game))
        finally:
            self.thinking = False

    async def command(self, ws: WebSocket, msg: dict, directory: Path | None) -> None:
        async with self.lock:
            if ws not in self.clients:
                return
            seat = self.clients[ws]
            if self.game.is_over:
                raise ValueError
            if (set(msg) == {"delay_ms"} and seat not in self.config.remote
                    and type(msg["delay_ms"]) is int and 0 <= msg["delay_ms"] <= 5000):
                self.config.delay_ms = msg["delay_ms"]
            elif seat is not None:
                if seat != self.game.current_player or msg.get("rev") != self.rev:
                    raise ValueError
                if msg.get("take_back") is True:
                    self.take_back()
                elif type(msg.get("action")) is int:
                    self.advance(msg["action"])
                else:
                    raise ValueError
            elif msg.get("control") == "step" and self.paused:
                await self.bot_move()
            elif msg.get("control") in ("play", "pause"):
                self.paused = msg["control"] == "pause"
            else:
                raise ValueError
            await self.publish(directory)

    def save(self, directory: Path) -> None:
        """Local, trusted saves only. Tokens and RNG seed must stay server-side."""
        path = directory / (self.code + ".json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(config=self.config.model_dump(), entropy=self.entropy,
                                        tokens=self.tokens, invites=self.invites, moves=self.history, undone=self.undone,
                                        paused=self.paused, summary=self.summary())), encoding="utf-8")
        _archive_io(lambda: temp.replace(path))

    @classmethod
    def load(cls, path: Path) -> Room:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Older saves were played without offers. Keep their original rules.
        data["config"].setdefault("player_trades", False)
        room = cls(Config(**data["config"]), path.stem, data["entropy"])
        room.tokens, room.invites = data["tokens"], data["invites"]
        for move in data["moves"]:
            room.advance(move)
        room.paused, room.undone = data["paused"], data.get("undone", 0)
        room.played = data.get("summary", {}).get("played", room.played)
        return room
