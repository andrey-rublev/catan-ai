"""Serve seat-safe frames and keep first attempts alongside the local game archive."""
from datetime import date, datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StrictInt

from .views import describe, snapshot, turn_events

LOCK = Lock()
QUESTIONS = {
    "opening": "Where should you settle?",
    "robber": "Where should the robber go, and who should you steal from?",
    "build": "What should you build or buy?",
    "road": "Which road gives you the best chance?",
    "trade": "Which bank or port trade helps most?",
    "endgame": "Can you win in one move?",
}


def today() -> date:
    return datetime.now(timezone.utc).date()


@lru_cache(maxsize=1)
def pack() -> dict[str, dict]:
    from .puzzles import PACK
    return {p["id"]: p for p in json.loads(PACK.read_bytes())}


def daily(day: date) -> list[dict]:
    from .puzzles import THEMES
    rng = Random(day.toordinal())
    themes = list(THEMES)
    themes.pop(day.toordinal() % len(themes))
    choices: list[dict] = []
    for theme in themes:
        candidates = [p for p in pack().values() if p["theme"] == theme]
        start = rng.randrange(len(candidates))
        for p in candidates[start:] + candidates[:start]:
            if all(p["difficulty"] != other["difficulty"] and
                   p["state"]["seed"] != other["state"]["seed"] for other in choices):
                choices.append(p)
                break
        else:
            raise ValueError(f"Insufficient variety in {theme} puzzles")
    return sorted(choices, key=lambda p: p["difficulty"])


def progress(directory: Path, day: date, puzzle: dict | None = None, correct: bool = False) -> dict:
    path = directory / "puzzle-progress.json"
    stamp = day.isoformat()
    with LOCK:
        data = (json.loads(path.read_bytes()) if path.exists() else
                dict(rating=1000, solved=[], themes={}, streak=0, last=None))
        if data.get("day") != stamp:
            data.update(day=stamp, attempts={})
        if data["last"] and (day - date.fromisoformat(data["last"])).days > 1:
            data["streak"] = 0
        if puzzle and puzzle["id"] not in data["attempts"]:
            key = puzzle["id"]
            data["attempts"][key] = correct
            row = data["themes"].setdefault(puzzle["theme"], dict(right=0, total=0))
            row["total"] += 1
            row["right"] += int(correct)
            bonus = round(puzzle["difficulty"] / 10)
            data["rating"] += bonus + (10 if correct else -20)
            if correct and key not in data["solved"]:
                data["solved"].append(key)
            if data["last"] != stamp and all(p["id"] in data["attempts"] for p in daily(day)):
                data["last"] = stamp
                data["streak"] += 1
            directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)
    return {**data, "solved": len(data["solved"])}


def frame(puzzle: dict, play: bool = False) -> dict:
    from .puzzles import load_game
    game = load_game(puzzle)
    player = game.current_player
    events, log = [], []
    if play:
        before = game.state.public_view(player)
        game.step(puzzle["best"])
        after = game.state.public_view(player)
        events = turn_events(puzzle["best"], before, after)
        log.append((player, describe(puzzle["best"], before, after)))
    state = snapshot(game, player)
    if play:
        state["actions"] = []
    seats = ["human" if i == player else "neural" for i in range(4)]
    return dict(**state, seats=seats, requested=seats, colors=list(range(4)), search=[True]*4,
                log=log, events=events, paused=True, delay_ms=0, rev=1+int(play),
                roll=None, trade_result=None)


class Answer(BaseModel):
    action: StrictInt


def routes(directory: Path) -> APIRouter:
    router = APIRouter(prefix="/api/puzzles")

    def lookup(key: str) -> dict:
        if key not in pack():
            raise HTTPException(404, "Unknown puzzle")
        return pack()[key]

    @router.get("/themes")
    def themes() -> dict:
        from .puzzles import THEMES
        return {t: dict(name=name, ids=[p["id"] for p in pack().values() if p["theme"] == t])
                for t, name in THEMES.items()}

    @router.get("/daily")
    def current() -> dict:
        day = today()
        return dict(date=day, ids=[p["id"] for p in daily(day)], progress=progress(directory, day))

    @router.get("/{key}")
    def fetch(key: str) -> dict:
        p = lookup(key)
        return dict(id=key, theme=p["theme"], difficulty=p["difficulty"],
                    question=QUESTIONS[p["theme"]], frame=frame(p))

    @router.post("/{key}/answer")
    def answer(key: str, request: Answer) -> dict:
        p = lookup(key)
        if request.action not in p["legal"]:
            raise HTTPException(422, "Move unavailable")
        correct = request.action == p["best"]
        return dict(correct=correct, best=p["best"], chances=p["chances"],
                    explanation=p["explanation"], after=frame(p, True),
                    progress=progress(directory, today(), p, correct))

    return router
