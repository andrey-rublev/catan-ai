"""Is the Expert level still stronger than Hard, now that Hard is v11a-both?

Hard compares whole turns on ``deep``, close to Expert's ``huge``, so the two may play equally well. Expert may take far longer than
Hard's 50 ms. ``slow`` spends that time on both parts of the search: four times the rollouts (``vast``, 25.6% against ``huge`` alone)
and opening picks with twice the finalists and four times the forecasts. Neither has been tried on v11a-both.

Fixed before the first game:
  * one seat of each arm against three v11a-both, the same 600 fresh boards x 4 seats, trades on. One look, at the end.
  * An arm is a real level above Hard if it wins at least 26.5% and its 95% Wilson interval lies above 25%.
  * If ``today`` passes, Expert stays. If only ``slow`` passes, it is confirmed on 1,200 other boards (at least 1,259 of 4,800 wins)
    before it replaces Expert's settings, because it is the better of two. If neither passes, the app must not promise more than Hard.

    .venv\\Scripts\\python.exe tools/expert_gap.py --arm today      # resumes
    .venv\\Scripts\\python.exe tools/expert_gap.py --arm slow
    .venv\\Scripts\\python.exe tools/expert_gap.py --arm slow --confirm
    .venv\\Scripts\\python.exe tools/expert_gap.py --arm slow --time
"""
import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, Phase
from catan.rl import native
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves
from catan.server.policies import EXPERT

OUT = ROOT / "runs" / "expert_gap"
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
SEED, CONFIRM_SEED, TIMING_SEED = 2_670_000_000_000, 2_671_000_000_000, 2_672_000_000_000
ARMS = {
    "hard": {},
    "today": EXPERT,
    "slow": dict(plan_limit=800, plan_keep=24, plan_worlds=48, plan_final=192,
                 finalists=8, first_forecasts=8, later_forecasts=16),
}


@lru_cache(None)
def trader(arm: str) -> _CachedTrader:
    bot = _CachedTrader(Player(CHAMPION, None))
    for part in (bot.planner, bot.planner.opener):  # the opener is a bot of its own and plays the openings
        part.config = replace(part.config, **ARMS[arm])
        part.joint = part.config
    return bot


def match(seed: int, arm: str) -> dict:
    expert, hard, wins = trader(arm), trader("hard"), []
    expert.cache.clear(), hard.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            actor = expert if game.current_player == seat else hard
            game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def timing(arm: str, games: int) -> dict:
    """Milliseconds of one seat's decisions against three Hard AIs, opening settlements apart."""
    expert, hard, spent = trader(arm), trader("hard"), {"openings": [], "later": []}
    for n in range(games):
        expert.cache.clear(), hard.cache.clear()
        game = Game.new(4, seed=TIMING_SEED + n, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                game.step(moves[0])
                continue
            if game.current_player != n % 4:
                game.step(hard.act(game, moves))
                continue
            kind = "openings" if game.state.phase == Phase.SETUP_SETTLEMENT else "later"
            start = perf_counter()
            move = expert.act(game, moves)
            spent[kind].append(1000 * (perf_counter() - start))
            game.step(move)
    return {k: dict(n=len(v), mean=round(np.mean(v), 1), p95=round(np.percentile(v, 95), 1), slowest=round(max(v), 1))
            for k, v in spent.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=[a for a in ARMS if a != "hard"], required=True)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--games", type=int, default=3, help="for --time")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    if args.time:
        print(json.dumps(timing(args.arm, args.games), indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    first, boards = (CONFIRM_SEED, 1200) if args.confirm else (SEED, 600)
    name = f"{args.arm}-confirm" if args.confirm else args.arm
    done = refit.spread(range(first, first + boards), args.workers, OUT / f"{name}.jsonl", match, args.arm)
    result = refit.tally("match", done)
    result["passed"] = bool(result["wins"] >= 1259 if args.confirm else
                            result["rate"] >= .265 and result["wilson"][0] > .25)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
