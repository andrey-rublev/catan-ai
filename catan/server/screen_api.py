"""The web side of the screen coach: pictures in, the position and the best moves out.

A picture is read in memory and dropped. The last few positions are remembered, so that advice can follow separately.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from pathlib import Path
import sys
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.requests import ClientDisconnect
import numpy as np

from catan.table import advice
from catan.table.follow import Watch
from catan.table.screen_coach import Sight, Unclear, see

from .table_api import guard
from .views import board_data

WIDEST, TALLEST = 5120, 2880  # Pixels.
KEPT = 6


def picture(data: bytes, width: int, height: int) -> np.ndarray:
    if len(data) != 4 * width * height:
        raise HTTPException(400, "That picture is not complete")
    return np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3]


def describe(sight: Sight) -> dict:
    tracker = sight.tracker
    s, seats = tracker.state, range(len(tracker.names))
    return dict(
        key=sight.key, look=sight.look, board=dict(board_data(tracker.board), harbor_edges=tracker.start.island.harbor_edges), players=tracker.names, colors=tracker.start.colors, me=tracker.me,
        turn=s.current_player, owners=s.owners, buildings=s.buildings, roads=s.roads, robber=s.robber,
        points=[tracker.points(q) for q in seats], cards=[int(x) for x in tracker.belief.totals()], hand=sight.hand,
        dev_cards=sight.dev_cards, held=sight.held, dice=sight.dice, notes=sight.notes,
        rolled=sight.rolled, moment=sight.moment, phase=s.phase.name, discard=tracker.now.pending[tracker.me],
        offer=(o := tracker.now.offer) and dict(seat=o.seat, get=o.give, give=o.take))


def routes(dist: Path) -> APIRouter:
    router = APIRouter()
    api = APIRouter(prefix="/api/screen", dependencies=[Depends(guard)])
    seen: OrderedDict[str, Sight] = OrderedDict()
    watches: OrderedDict[str, Watch] = OrderedDict()
    lock = Lock()

    @router.get("/coach", include_in_schema=False)
    def page() -> FileResponse:
        if not (dist / "index.html").is_file():
            raise HTTPException(503, "Run npm run build in web first")
        return FileResponse(dist / "index.html", headers={
            "X-Frame-Options": "DENY", "Permissions-Policy": "display-capture=(self)"})

    @api.post("")
    async def look(
            request: Request, width: int = Query(ge=200, le=WIDEST), height: int = Query(ge=200, le=TALLEST),
            now: Literal["auto", "main", "roll", "robber", "discard"] = "auto", dev: str = Query(default="", pattern=r"^(\d{1,2}(,\d{1,2}){4})?$"),
            offer: str = Query(default="", pattern=r"^(\d{1,2}(,\d{1,2}){9})?$"),
            watch: str = Query(default="", pattern=r"^[\w-]{0,40}$"), agreed: bool = False) -> dict:
        """The position in one picture, sent as plain RGBA pixels. Pictures with the same ``watch`` show one game after another."""
        if not agreed:
            raise HTTPException(403, "Confirm first that this game is against bots, or that every player agreed")
        data = bytearray()
        try:
            async for part in request.stream():
                data += part
                if len(data) > 4 * width * height:
                    raise HTTPException(413, "That picture is too large")
        except ClientDisconnect:
            raise HTTPException(400, "That picture is not complete")

        def work() -> dict:
            with lock:
                before = next(reversed(seen.values()), None)
                following = watches.setdefault(watch, Watch()) if watch else Watch()
                while len(watches) > KEPT:
                    watches.popitem(last=False)
            cards = [int(x) for x in offer.split(",")] if offer else None
            swap = (cards[:5], cards[5:]) if cards and any(cards[:5]) and any(cards[5:]) else None
            try:
                sight = see(picture(bytes(data), width, height), now, [int(x) for x in dev.split(",")] if dev else None, before,
                            following, swap)
            except Unclear as why:
                return {"unclear": str(why)}
            with lock:
                seen[sight.key] = sight
                seen.move_to_end(sight.key)
                while len(seen) > KEPT:
                    seen.popitem(last=False)
            return describe(sight)

        return await asyncio.to_thread(work)

    @api.get("/{key}/advice")
    async def advise(key: str) -> dict:
        with lock:
            sight = seen.get(key)
        if sight is None:
            raise HTTPException(410, "The game has moved on")

        return await asyncio.to_thread(advice.for_screen, sight)

    @api.post("/refused")
    def refused(watch: str = Query(pattern=r"^[\w-]{1,40}$"), offer: str = Query(pattern=r"^\d{1,2}(,\d{1,2}){9}$")) -> dict:
        """Nobody took the viewer's offer: five cards given, then five wanted."""
        with lock:
            if watch not in watches:
                raise HTTPException(410, "The game has moved on")
            cards = [int(x) for x in offer.split(",")]
            watches[watch].refuse(cards[:5], cards[5:])
        return {}

    @api.post("/over")
    async def begin(request: Request, agreed: bool = False) -> dict:
        """Show the coach above the game on this computer's screen, for a player with a single one."""
        if not agreed:
            raise HTTPException(403, "Confirm first that this game is against bots, or that every player agreed")
        if request.client is None or request.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(403, "Start this on the computer you play on")
        try:
            from catan.overlay import coach
            await asyncio.to_thread(coach.start)
        except (ImportError, AttributeError):
            raise HTTPException(501, "The coach over the game needs Windows")
        except OSError as why:
            raise HTTPException(501, str(why))
        return coach.status()

    @api.get("/over")
    def state() -> dict:
        module = sys.modules.get("catan.overlay.coach")
        return module.status() if module else dict(running=False, error=None)

    @api.delete("/over")
    async def end() -> dict:
        if module := sys.modules.get("catan.overlay.coach"):
            await asyncio.to_thread(module.stop)
        return state()

    router.include_router(api)
    return router
