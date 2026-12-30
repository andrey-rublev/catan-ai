"""One local profile for solo games, derived from public results only."""
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from .history import archives

LEVELS = ("Easy", "Medium", "Hard", "Expert")
WIN, LOSS = (8, 16, 24, 28), (24, 16, 8, 8)


def opponent_level(seats: Iterable[str]) -> int:
    return max({"random": 0, "neural": 2, "expert": 3}.get(bot, 1)
               for bot in seats if bot != "human")


def profile(directory: Path) -> dict:
    # Imported copies have new filenames and may have different coach annotations.
    # Retain only result metadata while ordering the archive.
    results = {}
    for _, game in archives(directory):
        # The rating is about the standard island. The other maps have no Hard AI yet.
        if game.seats.count("human") != 1 or game.island is not None:
            continue
        try:
            date = datetime.fromisoformat(game.date)
        except ValueError:
            continue
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        seat = game.seats.index("human")
        level = opponent_level(game.seats)
        key = date, game.seed, tuple(game.seats), tuple(game.scores)
        results[key] = level, game.scores[seat], game.winner, seat

    rows = {name: dict(games=0, wins=0) for name in LEVELS}
    points = streak = longest = 0
    rating = 1000
    for key in sorted(results):
        level, score, winner, seat = results[key]
        row = rows[LEVELS[level]]
        row["games"] += 1
        points += score
        if winner == seat:
            row["wins"] += 1
            rating += WIN[level]
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
            if winner is not None:
                rating -= LOSS[level]
    for row in rows.values():
        row["win_rate"] = round(100 * row["wins"] / row["games"], 1) if row["games"] else 0
    count = len(results)
    return dict(games=count, wins=sum(row["wins"] for row in rows.values()),
                average_vp=round(points / count, 2) if count else 0,
                longest_win_streak=longest, rating=rating, difficulties=rows)
