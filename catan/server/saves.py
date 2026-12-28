"""Unfinished games on this computer: kept after every move, listed in the lobby and opened again on request."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
from typing import Awaitable, Callable

from fastapi import APIRouter, HTTPException, WebSocketDisconnect
from pydantic import BaseModel, Field

from .history import _archive_io
from .room import Room

CODE = re.compile(r"[0-9A-F]{8}")


class Known(BaseModel):
    """The games a browser has a seat in, each with one of its secret tokens."""
    games: dict[str, str] = Field(max_length=2000)


class Seat(BaseModel):
    token: str


class Saves:
    """Rooms in memory, and those on disk that are loaded only when somebody opens them."""

    def __init__(self, directory: Path | None, on_finish: Callable[[Room], Awaitable[None]]):
        self.directory, self.on_finish = directory, on_finish
        self.rooms: dict[str, Room] = {}
        self.loading = asyncio.Lock()

    def path(self, code: str) -> Path | None:
        return self.directory / f"{code}.json" if self.directory and CODE.fullmatch(code) else None

    async def find(self, code: str) -> Room | None:
        if code in self.rooms:
            return self.rooms[code]
        path = self.path(code)
        if path is None:
            return None
        async with self.loading:
            if code not in self.rooms and await asyncio.to_thread(path.is_file):
                try:
                    room = await asyncio.to_thread(Room.load, path)
                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    # One damaged save must not keep the app or the other games from opening.
                    logging.exception("Could not open the saved game %s", code)
                    return None
                room.on_finish = self.on_finish
                self.rooms[code] = room
        return self.rooms.get(code)

    async def summary(self, code: str, token: str) -> dict | None:
        """What the lobby shows of an unfinished game, for somebody with a seat in it."""
        if room := self.rooms.get(code):
            tokens, facts = room.tokens, room.summary()
        elif path := self.path(code):
            try:
                data = json.loads(await asyncio.to_thread(_archive_io, lambda: path.read_text(encoding="utf-8")))
                tokens, facts = data["tokens"], data.get("summary")
            except (OSError, ValueError, KeyError, TypeError):
                return None
            if facts is None:  # saved by an older version
                room = await self.find(code)
                facts = room.summary() if room else None
        else:
            return None
        if token not in tokens or facts is None or facts["over"] or not facts["moves"]:
            return None
        return dict(id=code, seat=tokens[token], **facts)

    async def unfinished(self, games: dict[str, str]) -> list[dict]:
        found = [await self.summary(code, token) for code, token in games.items()]
        return sorted(filter(None, found), key=lambda game: game["played"], reverse=True)

    async def delete(self, code: str, token: str) -> None:
        room = await self.find(code)
        if room is None or token not in room.tokens or room.tokens[token] in room.config.remote:
            raise HTTPException(403, "Only the host can delete this game")
        async with room.lock:
            if room.game.is_over:
                raise HTTPException(409, "This game is finished")
            clients = list(room.clients)
            room.clients.clear()  # Nobody left in the room can move, so nothing saves it again.
            room.wake.set()
            if path := self.path(code):
                await asyncio.to_thread(_archive_io, lambda: path.unlink(missing_ok=True))
            self.rooms.pop(code, None)
        for ws in clients:
            try:
                await asyncio.wait_for(ws.close(code=4403), 4)
            except (WebSocketDisconnect, RuntimeError, TimeoutError, OSError):
                pass


def routes(saves: Saves) -> APIRouter:
    api = APIRouter()

    @api.post("/api/games/unfinished")
    async def unfinished(known: Known) -> list[dict]:
        return await saves.unfinished(known.games)

    @api.post("/api/games/{code}/delete")
    async def delete(code: str, seat: Seat) -> dict:
        await saves.delete(code, seat.token)
        return {}

    return api
