"""Local-only routes for Tidehold's private player panel."""
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from catan.bridge import screens
from catan.bridge.runtime import Options, Player
from .policies import models


def local(request: Request) -> None:
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:\d+)?", host)
            or origin and origin != f"{request.url.scheme}://{host}"
            or request.headers.get("x-tidehold") != "bridge"):
        raise HTTPException(403, "Use the local Tidehold panel")


def routes(dist: Path) -> APIRouter:
    players: dict[str, Player] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for player in players.values():
            player.stop.set()
        await asyncio.gather(*(asyncio.to_thread(p.thread.join, 10) for p in players.values()))

    router = APIRouter(lifespan=lifespan)
    api = APIRouter(prefix="/api/bridge", dependencies=[Depends(local)])

    @router.get("/bridge")
    def page() -> FileResponse:
        if not (dist / "index.html").is_file():
            raise HTTPException(503, "Run npm run build in web first")
        return FileResponse(dist / "index.html", headers={"X-Frame-Options": "DENY"})

    @api.get("/setup")
    def setup() -> dict:
        return {**screens.detect(), "models": models()}

    @api.post("/setup/{action}")
    def install(action: Literal["install", "setup"]) -> dict:
        try:
            screens.setup(action)
        except (AttributeError, OSError):
            raise HTTPException(503, "Open the panel on Windows with WSL available")
        return {"opened": True}

    @api.get("")
    async def list_players() -> list[dict]:
        return [p.snapshot() for p in players.values()]

    @api.post("")
    async def start(options: Options) -> dict:
        if options.model not in {"latest", "medium"} and options.model not in models():
            raise HTTPException(400, "Unknown local model")
        for other in players.values():
            if other.thread.is_alive() and (
                options.name.casefold() == other.options.name.casefold()
                or options.screen and options.screen == other.options.screen
            ):
                raise HTTPException(409, "That profile or hidden screen is busy")
        player = Player(options)
        players[player.key] = player
        player.thread.start()
        return player.snapshot()

    @api.post("/{key}/{command}")
    async def control(key: str, command: str, token: str = "") -> dict:
        player = players.get(key)
        if not player:
            raise HTTPException(404, "Player not found")
        if command == "dismiss" and not player.thread.is_alive():
            del players[key]
            return {}
        try:
            if player.snapshot()["closed"]:
                raise ValueError("Player already closed")
            player.control(command, token)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return player.snapshot()

    router.include_router(api)
    return router
