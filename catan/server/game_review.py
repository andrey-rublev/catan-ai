"""Seat-authenticated decision review. Never serialize into history."""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
from random import Random

from fastapi import Response, WebSocket, WebSocketDisconnect
import numpy as np

from catan.engine import PublicView
from . import coach, habits, history, mistakes
from .policies import Policy
from .puzzles import MARGIN
from .room import Room
from .views import action_data

LIMIT = 60
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")
Decision = tuple[int, PublicView, list[int], int]


def clear_gain(gaps: np.ndarray) -> bool:
    return bool(gaps.mean() > max(MARGIN, 3 * gaps.std(ddof=1) / len(gaps)**.5))


def decisions(room: Room, seat: int) -> list[Decision]:
    game = history.initial_game(room)
    result = []
    for index, played in enumerate(room.history):
        if game.current_player == seat and len(legal := game.legal_actions()) > 1:
            result.append((index, game.state.public_view(seat), legal, played))
        game.step(played)
    return result


def analyze(policy: Policy, choices: list[Decision], seed: int = 7301) -> Iterator[dict]:
    """Freeze the challenger for each position before drawing any validation samples."""
    ranked = []
    matched = 0
    for count, (index, view, legal, played) in enumerate(choices, 1):
        picks = coach.shortlist(policy, view, legal)
        matched += played == picks[0]
        moves = [played, *(m for m in picks if m != played)]
        rng = Random(f"{seed}:screen:{index}")
        means = coach.paired(policy, view, moves, rng, 2).mean(axis=0)
        best = 1 + int(means[1:].argmax())
        if means[best] > means[0]:
            ranked.append((means[best] - means[0], index, view, played, moves[best]))
        yield dict(status="screen", done=count, total=len(choices))

    finalists = sorted(ranked, reverse=True)[:8]
    items = []
    for count, (_, index, view, played, better) in enumerate(finalists, 1):
        rng = Random(f"{seed}:verify:{index}")
        scores = coach.paired(policy, view, [played, better], rng, 20)
        gaps = scores[:, 1] - scores[:, 0]
        gap = float(gaps.mean())
        if clear_gain(gaps):
            moves = [dict(**action_data(m, view), chance=float(value))
                     for m, value in zip([played, better], scores.mean(axis=0))]
            items.append(dict(index=index, gap=gap, moves=moves, reason=coach.reason(view, better),
                              kind=habits.kind(view.phase.name, moves[0]["kind"])))
        yield dict(status="verify", done=count, total=len(finalists))
    items.sort(key=lambda item: -item["gap"])
    yield dict(status="done", compared=len(choices), matched=matched, items=items[:5])


def review(room: Room, seat: int) -> Iterator[dict]:
    cfg = room.config
    policy = coach.advisor(len(cfg.seats), cfg.player_trades, cfg.checkpoint, cfg.island)
    if policy.kind != "neural":
        yield dict(status="medium")
        return
    choices = decisions(room, seat)
    for frame in analyze(policy, choices):
        if frame["status"] == "done" and habits.eligible(room):
            by_index = {i: (view, legal) for i, view, legal, _ in choices}
            frame["_positions"] = [
                mistakes.position(*by_index[item["index"]], item) for item in frame["items"]
            ]
        yield frame


async def stream(ws: WebSocket, room: Room, seat: int, rooms: dict[str, Room],
                 directory: Path | None, browser: str, token: str) -> None:
    if seat in room.reviews:
        await ws.send_json(room.reviews[seat])
        return
    steps = review(room, seat)
    loop = asyncio.get_running_loop()
    # Never queue a whole game. Cancellation leaves at most one comparison in flight.
    while True:
        while any(r.thinking for r in rooms.values()):
            await asyncio.sleep(.05)
        frame = await loop.run_in_executor(WORKER, next, steps)
        # Strip practice data even if a second stream just finished this review.
        positions = frame.pop("_positions", [])
        if frame["status"] == "done" and seat not in room.reviews:
            room.reviews[seat] = frame
            if directory is not None:
                try:
                    await asyncio.to_thread(habits.record, directory, browser, room, token, frame,
                                            positions)
                    if positions:
                        frame["practice"] = True
                except (OSError, ValueError):
                    logging.warning("Could not save review habits")
        await ws.send_json(frame)
        if frame["status"] in ("medium", "done"):
            return


async def serve(ws: WebSocket, room: Room | None, rooms: dict[str, Room],
                directory: Path | None = None) -> None:
    browser = ""
    if directory is not None and room and room.config.seats.count("human") == 1:
        # Also cover existing saves created before the browser had a cookie.
        response = Response()
        browser = habits.owner(ws, response)
        await ws.accept(headers=[(b"set-cookie", response.headers["set-cookie"].encode("latin1"))])
    else:
        await ws.accept()
    try:
        token = await asyncio.wait_for(ws.receive_text(), 10)
        seat = room.tokens.get(token) if room else None
        if not room or seat is None or seat in room.config.remote or not room.game.is_over:
            await ws.close(code=4403)
            return
        job = asyncio.create_task(stream(ws, room, seat, rooms, directory, browser, token))
        left = asyncio.create_task(ws.receive())
        try:
            done, _ = await asyncio.wait([job, left], timeout=LIMIT,
                                         return_when=asyncio.FIRST_COMPLETED)
            if left in done:
                return
            if job in done:
                await job
            else:
                await ws.send_json(dict(status="timeout"))
        finally:
            for task in (job, left):
                task.cancel()
            await asyncio.gather(job, left, return_exceptions=True)
        await ws.close()
    except (WebSocketDisconnect, TimeoutError):
        return
    except Exception:
        logging.exception("Decision review failed")
        await ws.close(code=1011)
