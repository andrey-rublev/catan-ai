"""Is v11a-turns stronger when its whole-turn search may think longer than the Hard AI's 50 ms?

With v7a-trader's values a larger budget gained almost nothing over ``fast`` (docs/turn_teacher.md): the search was as
good as those values allowed. v11a-turns judges positions better, so that may have changed. A budget that is too slow
for Hard could still serve as a level above it. Hard and its 50 ms limit stay as they are.

Fixed before the first position:
  * offline: every budget decides on the same positions of fresh v11a-turns games. The chosen turns are rescored with
    v11a-turns' own values on 64 fresh worlds. Of the budgets whose whole 95% interval against ``fast`` is above zero,
    the one with the largest gain plays the match. If there is none, the idea is closed without a match.
  * match: one seat with that budget against three v11a-turns, fresh boards x 4 seats, 600 boards. It is worth building
    the level if it wins at least 26.5% and the 95% Wilson interval lies above 25%.
  * Offline uses the values to judge themselves, so only the match can show strength.

    .venv\\Scripts\\python.exe tools/deep_turns.py offline --games 60
    .venv\\Scripts\\python.exe tools/deep_turns.py match --budget large --boards 600
"""
import argparse
from dataclasses import asdict, fields
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, Phase, actions as A
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader
from catan.rl.search import JointSearch, SearchBot, TurnSearch
from catan.rl.trading import room_moves
from catan.rl.turn_plans import better_plan, evaluate
from catan.server.policies import EXPERT
from value_probe import clustered

OUT = ROOT / "runs" / "deep_turns"
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
SEEDS = dict(offline=2_560_000_000_000, match=2_561_000_000_000)
WORLDS, STEP = 64, 6
BUDGETS = {
    "fast": {},  # as installed
    "large": dict(plan_limit=400, plan_keep=10, plan_worlds=8, plan_final=32),
    "huge": EXPERT,  # what the app's Expert level plays
}


@lru_cache(None)
def trader(budget: str) -> _CachedTrader:
    """v11a-turns as the release gate plays it, with another budget for whole turns."""
    bot = _CachedTrader(Player(CHAMPION, None))
    bot.planner.config = TurnSearch(**(asdict(bot.planner.config) | BUDGETS[budget]))
    return bot


@lru_cache(None)
def plain() -> SearchBot:
    """The planner without whole turns, whose choice every budget tries to beat."""
    planner = trader("fast").planner
    config = JointSearch(**{f.name: getattr(planner.config, f.name) for f in fields(JointSearch)})
    bot = SearchBot(planner.main_policy, config)
    bot.use_values(planner.weights)
    return bot


def offline(seed: int) -> dict:
    """[gain, ms] of every budget on every STEP-th main-phase decision of one game."""
    actor, usual, bots = trader("fast"), plain(), [trader(name).planner for name in BUDGETS]
    actor.cache.clear()
    game, count, rows = Game.new(4, seed=seed, player_trades=True), seed % STEP, []
    while not game.is_over:
        moves = room_moves(game)
        legal = [i for i in moves if i < A.ACTION_SPACE_SIZE]
        if game.state.phase == Phase.MAIN and game.state.pending_offer is None and len(legal) > 1:
            count += 1
            if count % STEP == 0:
                view = game.state.public_view(game.current_player)
                choice, picks, times = usual.act(game, legal), [], []
                for i, bot in enumerate(bots):
                    start = perf_counter()
                    picks.append(better_plan(bot, view, choice, Random(1000 * count + i)))
                    times.append(1000 * (perf_counter() - start))
                arms, value = sorted({p for p in picks if p is not None}), {None: 0.}
                if arms:
                    out = evaluate(usual, view, [lambda sim: sim.step(choice), *arms], WORLDS,
                                   Random(f"deep-turns:{seed}:{count}"), view.turn + 4 * usual.config.rounds)
                    value.update(zip(arms, map(float, (out[:, 1:] - out[:, :1]).mean(0))))
                rows.append([[value[p], t] for p, t in zip(picks, times)])
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    return dict(seed=seed, rows=rows)


def compare(done: list[dict]) -> dict:
    data = np.array([row for g in done for row in g["rows"]])
    games = np.array([g["seed"] for g in done for _ in g["rows"]])
    points = lambda x: [round(1e4 * float(v), 1) for v in clustered(x, games)]
    out = dict(games=len(done), positions=len(data), unit="win points per 100 decisions, +- 95% by game")
    for i, name in enumerate(BUDGETS):
        gain, ms = data[:, i].T
        out[name] = dict(gain=points(gain), over_fast=points(gain - data[:, 0, 0]), changes=float((gain != 0).mean()),
                         ms_mean=float(ms.mean()), ms_p95=float(np.percentile(ms, 95)))
    return out


def match(seed: int, budget: str) -> dict:
    deep, hard, wins = trader(budget), trader("fast"), []
    deep.cache.clear(), hard.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            actor = deep if game.current_player == seat else hard
            game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SEEDS)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--boards", type=int, default=600)
    parser.add_argument("--budget", choices=[b for b in BUDGETS if b != "fast"], default="large")
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    first = SEEDS[args.step]
    if args.step == "offline":
        result = compare(refit.spread(range(first, first + args.games), args.workers, OUT / "offline.jsonl", offline))
    else:
        done = refit.spread(range(first, first + args.boards), args.workers, OUT / f"match-{args.budget}.jsonl", match,
                            args.budget)
        result = dict(budget=args.budget, **refit.tally("match", done))
    (OUT / f"{args.step}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
