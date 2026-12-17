import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from catan.engine import Board

from .policies import models
from .bridge import routes as bridge_routes
from .room import Config, Room
from .views import board_data

DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


class Invite(BaseModel):
    code: str


def create_app(directory: Path | None = None) -> FastAPI:
    rooms: dict[str, Room] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
            for path in directory.glob("????????.json"):
                rooms[path.stem] = await asyncio.to_thread(Room.load, path)
        yield
        for room in rooms.values():
            if room.worker:
                room.worker.cancel()

    api = FastAPI(lifespan=lifespan)

    @api.get("/api/checkpoints")
    def checkpoints() -> list[str]:
        return models()

    @api.get("/api/board")
    def preview(seed: int, separate_red: bool = True) -> dict:
        return board_data(Board.generate(seed, separate_red=separate_red))

    @api.post("/api/games")
    async def create(config: Config) -> dict:
        if config.seed is None:
            config.seed = secrets.randbelow(1_000_000_000)
        code = secrets.token_hex(4).upper()
        room = await asyncio.to_thread(Room, config, code, secrets.randbits(128))
        if directory:
            await asyncio.to_thread(room.save, directory)
        rooms[code] = room
        return dict(id=code, tokens=room.tokens, invites=room.invites)

    @api.post("/api/join")
    async def join(invite: Invite) -> dict:
        game, _, key = invite.code.strip().upper().partition("-")
        room = rooms.get(game)
        if room:
            async with room.lock:
                if key in room.invites:
                    seat = room.invites.pop(key)
                    token = secrets.token_urlsafe(24)
                    room.tokens[token] = seat
                    await room.publish(directory)
                    return dict(id=game, tokens={token: seat}, invites={})
        raise HTTPException(404, "Unknown or already claimed invitation")

    @api.websocket("/api/games/{code}")
    async def connect(ws: WebSocket, code: str) -> None:
        await ws.accept()
        room = rooms.get(code)
        try:
            auth = await asyncio.wait_for(ws.receive_json(), 10)
            token = auth.get("token") if isinstance(auth, dict) else None
            if not room or not isinstance(token, str) or token not in room.tokens:
                await ws.close(code=4403)
                return
            async with room.lock:
                room.clients[ws] = room.tokens[token]
                await room.send(ws)
                if room.worker is None or room.worker.done():
                    room.worker = asyncio.create_task(room.bots(directory))
            while ws in room.clients:
                msg = await ws.receive_json()
                try:
                    if not isinstance(msg, dict):
                        raise ValueError
                    await room.command(ws, msg, directory)
                except (ValueError, IndexError, OverflowError):
                    async with room.lock:
                        await ws.send_json({"error": "Move unavailable. Check whose turn it is."})
        except (WebSocketDisconnect, TimeoutError, ValueError):
            pass
        finally:
            if room:
                room.clients.pop(ws, None)
                if not room.clients:
                    room.wake.set()

    api.include_router(bridge_routes(DIST))
    if DIST.is_dir():
        api.mount("/", StaticFiles(directory=DIST, html=True), name="web")
    return api


app = create_app(Path(os.environ["TIDEHOLD_SAVES"]) if os.getenv("TIDEHOLD_SAVES") else None)
