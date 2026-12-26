"""Does v11a-turns open better when its new values judge the opening forecasts?

An opening forecast plays the draft and about three rounds, then asks a network for a value. v11a-turns still asks its
first network there. The second one predicts Hard AI games better, and it learned from positions after the opening,
which is where the forecasts end. It has never been tried there, because no match had tested it.

Only the first two settlements change. Fixed before the first game:
  * ``values`` is today's opening with the second network at the end of each forecast. The draft inside a forecast, and
    rivals in it, keep the first network. ``deep`` adds the settings of docs/openings.json, which missed their gate with
    the first network (25.73%).
  * One seat opens the new way and three v11a-turns play on, all four seats of each board. Each game is compared with
    the game in which that seat opens as usual. If both openings are equal, so are the games, and nothing is played.
  * PRIMARY: extra wins per 100 games, on 500 fresh boards. The better arm gets a release gate on new seeds if it gains
    at least 1.5 and its whole 95% interval (by board) is above zero. ``deep`` alone passed a screen with +2.33 and then
    missed, so this asks for more than that screen did. Otherwise the idea is closed.

    .venv\\Scripts\\python.exe tools/opening_values.py --boards 500
"""
import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import value_refit as refit
from catan.engine import Game
from catan.rl.search import OpeningSearch, SearchBot
from catan.rl.trading import room_moves
from deep_turns import trader
from opening_probe import report

OUT = ROOT / "runs" / "opening_values"
SEED = 2_580_000_000_000
ARMS = {"values": None, "deep": ROOT / "docs" / "openings.json"}


@lru_cache(None)
def opener(arm: str) -> SearchBot:
    planner = trader("fast").planner
    config = planner.config
    if ARMS[arm]:
        config = OpeningSearch(**(asdict(config) | json.loads(ARMS[arm].read_text())))
    bot = SearchBot(planner.main_policy, config)
    bot.forecast_values = planner.weights
    return bot


def finish(game: Game) -> int:
    hard = trader("fast")
    while not game.is_over:
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else hard.act(game, moves))
    return game.winner


def draft(seed: int, seat: int = -1, bot: SearchBot | None = None) -> tuple[Game, list[int], float]:
    """The game after setup, its moves, and the longest time that ``bot`` thought."""
    game, hard, line, slowest = Game.new(4, seed=seed, player_trades=True), trader("fast"), [], 0.
    while not game.state.turn:
        moves, start = room_moves(game), perf_counter()
        mine = game.current_player == seat
        line.append(moves[0] if len(moves) == 1 else (bot if mine else hard).act(game, moves))
        slowest = max(slowest, mine * (perf_counter() - start))
        game.step(line[-1])
    return game, line, slowest


def board(seed: int, arms: list[str]) -> dict:
    trader("fast").cache.clear()
    game, usual, _ = draft(seed)
    winner, rows, played = finish(game), [], {}
    for arm in arms:
        for seat in range(4):
            game, line, slowest = draft(seed, seat, opener(arm))
            key = tuple(line)
            if line != usual and key not in played:
                played[key] = finish(game)
            won = (played[key] if line != usual else winner) == seat
            rows.append(dict(arm=arm, seat=seat, changed=line != usual, won=won, usual=winner == seat,
                             slowest=round(slowest, 2)))
    return dict(seed=seed, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boards", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--name", default="screen")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    arms = list(ARMS)
    done = refit.spread(range(args.seed, args.seed + args.boards), args.workers, OUT / f"{args.name}.jsonl", board, arms)
    result = dict(boards=len(done), **report(done, arms))
    (OUT / f"{args.name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
