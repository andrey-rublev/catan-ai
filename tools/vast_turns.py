"""Does the whole-turn search gain from still more time than ``huge``, the Expert level's budget?

Listing turns and playing them out is compiled now (docs/native_rollout.md), so ``huge`` fits into Hard's 50 ms and a level above
it can afford several times the rollouts.

Fixed before the first game:
  * one v11a-turns with ``vast`` against three v11a-turns with ``huge``, 600 fresh boards x 4 seats.
  * ``vast`` is worth using if it wins at least 26.5% and the 95% Wilson interval lies above 25%. One look, at the end.
  * No other budget is tried on these boards.

    .venv\\Scripts\\python.exe tools/vast_turns.py --time        # p95 on one pinned core; keep the computer idle
    .venv\\Scripts\\python.exe tools/vast_turns.py               # the match; resumes
"""
import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader
from catan.rl.search import TurnSearch
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "vast_turns"
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
SEED, TIMING_SEED = 2_630_000_000_000, 2_631_000_000_000
BUDGETS = {
    "huge": json.loads((ROOT / "docs" / "turn_plans_huge.json").read_text()),
    "vast": dict(plan_limit=800, plan_keep=24, plan_worlds=48, plan_final=192),
}


@lru_cache(None)
def trader(budget: str) -> _CachedTrader:
    bot = _CachedTrader(Player(CHAMPION, None))
    bot.planner.config = TurnSearch(**(asdict(bot.planner.config) | BUDGETS["huge"] | BUDGETS[budget]))
    return bot


def match(seed: int) -> dict:
    vast, huge, wins = trader("vast"), trader("huge"), []
    vast.cache.clear(), huge.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            actor = vast if game.current_player == seat else huge
            game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def timing() -> dict:
    from unittest.mock import patch
    from catan.rl.v8_play import timing as play

    bot = trader("vast")
    bot.cache.clear()
    with patch("catan.rl.v8_play.build", lambda player, point: bot):
        return play(None, None, TIMING_SEED, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--boards", type=int, default=600)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    if args.time:
        print(json.dumps(timing()))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    done = refit.spread(range(SEED, SEED + args.boards), args.workers, OUT / "match.jsonl", match)
    result = refit.tally("match", done)
    result["passed"] = args.boards == 600 and result["rate"] >= .265 and result["wilson"][0] > .25
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
