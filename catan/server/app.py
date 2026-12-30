import asyncio
import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from catan.engine import ISLANDS, make_board

from . import game_review, habits, history, mistakes, openings, puzzle_api, screen_api, table_api
from .coach import advisor, suggest
from .policies import models
from .profile import profile
from .room import Config, Room
from .saves import Saves, routes as save_routes
from .views import board_data

DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


class Invite(BaseModel):
    code: str


class CoachRequest(BaseModel):
    token: str
    rev: int


def create_app(directory: Path | None = None, *, games: Path = Path("runs/games")) -> FastAPI:
    pending: dict[str, asyncio.Task] = {}

    async def finish(room: Room) -> None:
        code = room.code
        try:
            replay, decisions = await asyncio.to_thread(history.capture, room)
            await asyncio.to_thread(replay.save, games, code)
        except Exception:
            logging.exception("Could not archive %s", code)
            return

        async def enrich() -> None:
            try:
                await asyncio.to_thread(history.analyze, replay, decisions, games, code,
                                        room.config.checkpoint)
            except Exception:
                logging.exception("Could not analyze %s", code)
            finally:
                pending.pop(code, None)

        pending[code] = asyncio.create_task(enrich())

    saves = Saves(directory, finish)
    rooms = saves.rooms

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
        yield
        await asyncio.gather(*pending.values())
        for room in rooms.values():
            if room.worker:
                room.worker.cancel()

    api = FastAPI(lifespan=lifespan)

    @api.get("/api/profile")
    def player_profile() -> dict:
        stats = profile(games)
        puzzles = puzzle_api.progress(games, puzzle_api.today())
        if puzzles["themes"]:
            stats["puzzles"] = puzzles
        return stats

    @api.get("/api/checkpoints")
    def checkpoints() -> list[str]:
        return models()

    @api.get("/api/board")
    def preview(seed: int, separate_red: bool = True, island: str | None = None) -> dict:
        if island is not None and island not in ISLANDS:
            raise HTTPException(404, "Unknown island")
        return board_data(make_board(island, seed, separate_red=separate_red))

    @api.get("/api/islands")
    def islands() -> list[dict]:
        return [dict(id=name, title=island.title, about=island.about) for name, island in ISLANDS.items()]

    @api.post("/api/games")
    async def create(config: Config, request: Request, response: Response) -> dict:
        if config.seed is None:
            config.seed = secrets.randbelow(1_000_000_000)
        code = secrets.token_hex(4).upper()
        room = await asyncio.to_thread(Room, config, code, secrets.randbits(128))
        if directory:
            await asyncio.to_thread(room.save, directory)
        room.on_finish = finish
        rooms[code] = room
        if config.seats.count("human") == 1:
            habits.owner(request, response)
        return dict(id=code, tokens=room.tokens, invites=room.invites)

    @api.post("/api/join")
    async def join(invite: Invite) -> dict:
        game, _, key = invite.code.strip().upper().partition("-")
        room = await saves.find(game)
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
        room = await saves.find(code)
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

    @api.websocket("/api/games/{code}/review")
    async def private_review(ws: WebSocket, code: str) -> None:
        await game_review.serve(ws, await saves.find(code), rooms, games)

    @api.post("/api/games/{code}/coach")
    async def coach(code: str, request: CoachRequest) -> dict:
        room = await saves.find(code)
        seat = room.tokens.get(request.token) if room else None
        if room is None or seat is None:
            raise HTTPException(403, "A human seat is required")
        if request.rev != room.rev:
            return {"stale": True}
        if seat != room.game.current_player or room.game.is_over:
            raise HTTPException(403, "Wait for your turn")
        # No await between authorization and capture. Never hold the room
        # lock or pass the live state to the analysis thread.
        view = room.game.state.public_view(seat)
        moves = room.game.legal_actions()
        path = room.config.checkpoint

        def compute() -> dict:
            policy = advisor(view.num_players, view.player_trades, path, view.board.name)
            return suggest(view, moves, policy)

        result = await asyncio.to_thread(compute)
        return dict(rev=request.rev, **result) if request.rev == room.rev else {"stale": True}

    api.include_router(save_routes(saves))
    api.include_router(habits.routes(games))
    api.include_router(mistakes.routes(games))
    api.include_router(openings.routes())
    api.include_router(puzzle_api.routes(games))
    api.include_router(history.routes(games, pending))
    api.include_router(table_api.routes(games.parent / "table", DIST))
    api.include_router(screen_api.routes(DIST))
    if not getattr(sys, "frozen", False):
        from .bridge import routes as bridge_routes
        api.include_router(bridge_routes(DIST))
    if DIST.is_dir():
        # Windows MIME associations vary by machine. Workers require JavaScript.
        @api.get("/sw.js", include_in_schema=False)
        def worker() -> FileResponse:
            return FileResponse(DIST / "sw.js", media_type="text/javascript",
                                headers={"Cache-Control": "no-cache"})

        @api.get("/manifest.webmanifest", include_in_schema=False)
        def manifest() -> FileResponse:
            return FileResponse(DIST / "manifest.webmanifest", media_type="application/manifest+json")

        api.mount("/", StaticFiles(directory=DIST, html=True), name="web")
    return api


app = create_app(Path(os.environ["TIDEHOLD_SAVES"]) if os.getenv("TIDEHOLD_SAVES") else None)
