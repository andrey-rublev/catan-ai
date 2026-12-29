"""How much slower than today's Hard are the settings that won the screen? Rules: docs/settings_screen.md.

    .venv\\Scripts\\python.exe -u tools/settings_timing.py --games 40     through the PC's queue; one processor thread

Every version plays the same boards as the release gate's timer does: one seat against three HeuristicBots. The versions take turns game by game,
so whatever else the computer does hits all of them alike. Only the ratios count here; 45 ms is a limit for one idle laptop core.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import settings_screen as S
from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl.trading import room_moves

START = 2_875_000_000_000
TOO_SLOW = 1.9  # times today's Hard, which takes about 23 of the 45 ms on the laptop
SLOW = ("width", "search.rounds")  # what can cost time; the other winners only change numbers


def arms(levels: list[int]) -> dict[str, tuple[int, ...]]:
    """Today's Hard, all winners, and the winners without one or both of the slow ones."""
    without = lambda *names: tuple(t if name in names else level for name, level, t in zip(S.KNOBS, levels, S.TODAY, strict=True))
    return {"today": S.TODAY, "all": without(), **{f"without {name}": without(name) for name in SLOW}, "without both": without(*SLOW)}


def time_game(levels: tuple[int, ...], seed: int, seat: int, calls: dict[str, list[float]]) -> None:
    bot, medium = S.build(levels), HeuristicBot()
    game = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        if game.current_player != seat:
            game.step(medium.act(game, moves))
            continue
        start = perf_counter()
        move = bot.act(game, moves)
        ms = 1000 * (perf_counter() - start)
        if len(moves) > 1:
            if max(moves) >= A.OFFER:
                calls["trade"].append(ms)
            if game.state.pending_offer is None:
                calls["build"].append(ms)
        game.step(move)


def summary(calls: dict[str, dict[str, list[float]]]) -> dict:
    rows = {arm: {kind: dict(n=len(ms), mean=round(float(np.mean(ms)), 2), p95=round(float(np.percentile(ms, 95)), 2)) for kind, ms in kinds.items()}
            for arm, kinds in calls.items()}
    for row in rows.values():
        row["times_today"] = round(max(row[kind]["p95"] / rows["today"][kind]["p95"] for kind in ("trade", "build")), 3)
        row["fast_enough"] = row["times_today"] <= TOO_SLOW
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--out", type=Path, default=S.OUT / "timing.json")
    args = parser.parse_args()
    versions = arms(json.loads((S.OUT / "screen.json").read_text())["levels"])
    for levels in versions.values():  # loading the networks is not thinking
        time_game(levels, START - 1, 0, dict(trade=[], build=[]))
    calls = {arm: dict(trade=[], build=[]) for arm in versions}
    for i in range(args.games):
        for arm, levels in versions.items():
            time_game(levels, START + i, i % 4, calls[arm])
        print(i + 1, "of", args.games, flush=True)
    rows = summary(calls)
    args.out.write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
