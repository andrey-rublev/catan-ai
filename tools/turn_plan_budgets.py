"""Compare turn-plan budgets offline: what each one's chosen turn is worth on fresh worlds, and what it costs.

Every budget decides on the same positions. The turns they pick are then rescored against the champion's choice
on shared worlds no budget has seen, so the gains carry no selection bias. This ranks budgets by the champion's
own evaluator far more precisely than games can. It does not replace the match or the gate.

    .venv\\Scripts\\python.exe tools/turn_plan_budgets.py --games 24
"""
import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import Game, Phase, actions as A
from catan.rl.search import SearchBot, TurnSearch
from catan.rl.train import worker_pool
from catan.rl.trading import room_moves
from catan.rl.turn_plans import better_plan, evaluate
from turn_plan_match import build


def parse(text: str) -> dict:
    """limit/keep/worlds/final[/errors]"""
    limit, keep, worlds, final, *errors = text.split("/")
    return dict(plan_limit=int(limit), plan_keep=int(keep), plan_worlds=int(worlds), plan_final=int(final),
                plan_errors=float(errors[0]) if errors else 1.5)


def positions(seed: int, budgets: list[str], worlds: int, step: int) -> list[tuple[int, list[tuple[float, float]]]]:
    """(seed, [(gain, ms) per budget]) for every step-th main-phase decision of one game."""
    trader = build("hard")
    plain = SearchBot(trader.planner.weights, trader.planner.config)
    bots = [SearchBot(plain.weights, TurnSearch(**asdict(plain.config), **parse(b))) for b in budgets]
    game, count, rows = Game.new(4, seed=seed, player_trades=True), seed % step, []
    while not game.is_over:
        moves = room_moves(game)
        if len(moves) == 1:
            game.step(moves[0])
            continue
        legal = [i for i in moves if i < A.ACTION_SPACE_SIZE]
        if game.state.phase == Phase.MAIN and game.state.pending_offer is None and len(legal) > 1:
            count += 1
            if count % step == 0:
                view = game.state.public_view(game.current_player)
                choice = plain.act(game, legal)
                picks, times = [], []
                for i, bot in enumerate(bots):
                    start = perf_counter()
                    picks.append(better_plan(bot, view, choice, Random(1000 * count + i)))
                    times.append(1000 * (perf_counter() - start))
                arms = sorted({p for p in picks if p is not None})
                value = dict.fromkeys([None], 0.)
                if arms:
                    out = evaluate(plain, view, [lambda sim: sim.step(choice), *arms], worlds,
                                   Random(f"fresh {seed} {count}"), view.turn + 4 * plain.config.rounds)
                    value.update(zip(arms, (out[:, 1:] - out[:, :1]).mean(0)))
                rows.append((seed, [(value[p], t) for p, t in zip(picks, times)]))
        game.step(trader.act(game, moves))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", default="60/4/3/6,150/8/4/16,400/10/8/32", help="limit/keep/worlds/final[/errors]")
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2_420_000_000_000)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    budgets = args.budgets.split(",")
    work = partial(positions, budgets=budgets, worlds=args.worlds, step=args.step)
    with worker_pool(args.workers) as pool:
        games = [rows for rows in pool.map(work, range(args.seed, args.seed + args.games)) if rows]
    data = np.array([row for rows in games for _, row in rows])
    owner = np.repeat(np.arange(len(games)), [len(rows) for rows in games])

    def error(x: np.ndarray) -> float:
        by_game = np.bincount(owner, x - x.mean())
        return 1.96e4 * by_game.std(ddof=1) * len(games) ** .5 / len(x)

    print(f"{len(data)} positions, {len(games)} games. Gains in win points per 100 decisions, +-95% by game")
    for i, budget in enumerate(budgets):
        gain, ms = data[:, i].T
        behind = data[:, i, 0] - data[:, -1, 0]
        print(f"{budget:18} gain {1e4 * gain.mean():7.1f} +-{error(gain):5.1f}  "
              f"vs last {1e4 * behind.mean():6.1f} +-{error(behind):5.1f}  "
              f"changes {(gain != 0).mean():5.1%}  ms mean {ms.mean():5.1f}  p90 {np.percentile(ms, 90):5.1f}  "
              f"p95 {np.percentile(ms, 95):5.1f}")


if __name__ == "__main__":
    main()
