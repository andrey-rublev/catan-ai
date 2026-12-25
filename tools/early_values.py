"""An early look at rl_v11: does its 6-hour value network win games, and is a separate value network fast enough?

The PC goes on collecting and plays its own match with the final network (docs/hard_values.md). Fixed before the first
game here:
  * The network is runs/hard_values/value-first.npz, the one that passed the 6-hour check. Nothing is trained or chosen.
  * match: one seat with its values and ``fast`` turn plans against three Hard AIs (v7a-turns), 1,200 fresh boards x
    4 seats, the same games as the PC's match but twice as many. The bar stays 26.5%.
  * The result installs nothing and does not change the PC's match or its bar, whatever it is.
  * latency: every build of a few fresh games on one core. "copy" uses today's values from a second copy of the network,
    so it shows what a separate network costs by itself. The release gate allows 50 ms p95.

    .venv\\Scripts\\python.exe tools/early_values.py latency --games 12
    .venv\\Scripts\\python.exe tools/early_values.py match --games 1200
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game
from catan.rl.portable import PortableModel
from catan.rl.serving import _pin
from catan.rl.trading import TradeBot, room_moves
from catan.rl.train import worker_pool
from turn_plan_match import BASE, build

OUT = ROOT / "runs" / "early_values"
NETWORK = ROOT / "runs" / "hard_values" / "value-first.npz"
SEEDS = dict(match=2_503_000_000_000, latency=2_504_000_000_000)
ARMS = ("today", "copy", "new")


@lru_cache(None)
def trader(arm: str) -> TradeBot:
    """The Hard AI, with the values of ``arm``. Its ranking of moves in the main phase is always today's."""
    model = PortableModel(ROOT / "checkpoints" / BASE / "hard.npz")
    bot = TradeBot(model.cpu_weights(), build("fast").planner.config, trade_search=model.trade_search,
                   trade_settings=model.trade_settings)
    if arm != "today":
        today = bot.planner.weights
        if arm == "copy":
            values = {k: v.copy() for k, v in today.items()}
        else:
            with np.load(NETWORK) as data:
                values = dict(data)
        # The negotiator holds the same planner, so it judges exchanges with these values too.
        bot.planner.weights, bot.planner.main_policy = values, today
    return bot


def match(seed: int) -> dict:
    refit.trader = lambda: trader("new")
    return refit.match(seed)


def latency(games: int) -> dict:
    """All arms on every build of the same games, which the new values play. They take turns at going first."""
    _pin()
    bots, times, changed = {arm: trader(arm) for arm in ARMS}, {arm: [] for arm in ARMS}, dict(copy=0, new=0)
    for seed in range(SEEDS["latency"], SEEDS["latency"] + games):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1 or not game.state.turn or game.state.pending_offer is not None:
                game.step(moves[0] if len(moves) == 1 else bots["today" if not game.state.turn else "new"].act(game, moves))
                continue
            shift, choice = len(times["new"]) % len(ARMS), {}
            for arm in ARMS[shift:] + ARMS[:shift]:
                start = perf_counter()
                choice[arm] = bots[arm].act(game, moves)
                times[arm].append(1000 * (perf_counter() - start))
            for arm in changed:
                changed[arm] += choice[arm] != choice["today"]
            game.step(choice["new"])
    n = len(times["new"])
    return dict(builds=n, changed={arm: x / n for arm, x in changed.items()},
                **{arm: dict(mean=float(np.mean(t)), p95=float(np.percentile(t, 95)), maximum=max(t))
                   for arm, t in times.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SEEDS)
    parser.add_argument("--games", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "latency":
        with worker_pool(1) as pool:  # A pinned process must not go on to do anything else.
            result = pool.submit(latency, args.games).result()
    else:
        first = SEEDS["match"]
        result = refit.tally("match", refit.spread(range(first, first + args.games), args.workers, OUT / "match.jsonl", match))
    (OUT / f"{args.step}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
