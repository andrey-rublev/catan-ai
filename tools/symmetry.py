"""Does the Hard AI win more games when its network gives one answer for a position however the board is turned?

The board has six rotations and reflections that keep the harbours in place, and the network's answers for them differ
by about 4 points. Fixed before the first game:
  * One seat uses the present network averaged over the six: the mean win value, and the mean logits for its moves,
    with each move turned back. Nothing is trained. Everything else is the Hard AI (v7a-turns).
  * PRIMARY: real games against three Hard AIs, 600 fresh boards x 4 seats. Worth more work if it wins at least 26.5%.
  * The time limit is ignored in the match. ``latency`` reports the cost on fresh games, on one core.

    .venv\\Scripts\\python.exe tools/symmetry.py match --games 600
    .venv\\Scripts\\python.exe tools/symmetry.py latency --games 6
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

from catan.engine import ACTION_SPACE_SIZE, Game, actions as A
from catan.rl import adaptive, rollout, search, trade_search_value, turn_plans
from catan.rl.encode import EDGES, TILES, VERTICES
from catan.rl.portable import PortableModel
from catan.rl.serving import _pin
from catan.rl.trading import TradeBot, room_moves
from catan.rl.train import worker_pool
from turn_plan_match import BASE, build
import value_refit as refit
from value_gaps import symmetries

OUT = ROOT / "runs" / "symmetry"
SEEDS = dict(match=2_490_000_000_000, latency=2_491_000_000_000)


def turned_actions(columns: np.ndarray) -> np.ndarray:
    """Where each policy output moves under the symmetry that reads the input ``columns``."""
    actions, start = np.arange(ACTION_SPACE_SIZE), 0
    # Each kind of place: its input block, and the first action and number of actions per place of each move there.
    for (count, width), moves in ((TILES, [(A.ROBBER, 5)]), (VERTICES, [(A.SETTLEMENT, 1), (A.CITY, 1)]),
                                  (EDGES, [(A.ROAD, 1)])):
        image = np.argsort((columns[start:start + count * width:width] - start) // width)
        for first, size in moves:
            actions[first:first + count * size] = (first + image[:, None] * size + np.arange(size)).ravel()
        start += count * width
    return actions


def turned(w: rollout.Weights, columns: np.ndarray) -> rollout.Weights:
    """Weights that answer for ``x`` as ``w`` does for ``x[columns]``, with its moves turned back.

    Only the first layer and the general policy layer know places by number.
    """
    actions = turned_actions(columns)
    return {**w, "first.weight": w["first.weight"][:, np.argsort(columns)],
            "policy.weight": w["policy.weight"][actions], "policy.bias": w["policy.bias"][actions]}


class Averaged:
    """One network's six turned copies. Not a dict, so code that was not told about it fails instead of using one."""

    def __init__(self, w: rollout.Weights):
        self.copies = [turned(w, columns) for columns in symmetries()]


def predict(w, x, mask):
    if not isinstance(w, Averaged):
        return rollout.predict(w, x, mask)
    logits, values = zip(*(rollout.predict(copy, x, mask) for copy in w.copies))
    return np.mean(logits, 0), np.mean(values, 0)


def predict_values(w, x, *, skip_zeros=False):
    if not isinstance(w, Averaged):
        return rollout.predict_values(w, x, skip_zeros=skip_zeros)
    return np.mean([rollout.predict_values(copy, x, skip_zeros=skip_zeros) for copy in w.copies], 0)


def install() -> None:
    """Let the planner and the negotiator of this process use averaged networks. Ordinary weights act as before."""
    search.predict = trade_search_value.predict = predict
    adaptive.predict_values = turn_plans.predict_values = predict_values


@lru_cache(None)
def trader() -> TradeBot:
    install()
    model = PortableModel(ROOT / "checkpoints" / BASE / "hard.npz")
    bot = TradeBot(model.cpu_weights(), build("fast").planner.config, trade_search=model.trade_search,
                   trade_settings=model.trade_settings)
    bot.planner.weights = Averaged(model.cpu_weights())  # The negotiator holds the same planner.
    return bot


def match(seed: int) -> dict:
    refit.trader = trader
    return refit.match(seed)


def latency(games: int) -> dict:
    """Both bots on every build of the same games, which the averaged one plays."""
    _pin()
    bots, times = dict(today=build("fast"), averaged=trader()), dict(today=[], averaged=[])
    changed = 0
    for seed in range(SEEDS["latency"], SEEDS["latency"] + games):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves, choices = room_moves(game), []
            if len(moves) == 1 or not game.state.turn:
                game.step(moves[0] if len(moves) == 1 else bots["today"].act(game, moves))
                continue
            bots["today"].planner.cache.clear()
            building = game.state.pending_offer is None
            for name, bot in bots.items():
                start = perf_counter()
                choices.append(bot.act(game, moves))
                if building:
                    times[name].append(1000 * (perf_counter() - start))
            changed += building and choices[0] != choices[1]
            game.step(choices[1])
    return dict(builds=len(times["today"]), changed=changed / len(times["today"]),
                **{name: dict(mean=np.mean(t), p95=np.percentile(t, 95), maximum=max(t)) for name, t in times.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SEEDS)
    parser.add_argument("--games", type=int, default=600)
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
