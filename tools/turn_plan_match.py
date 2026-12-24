"""Screen turn-plan budgets: one planning seat against three current Hard AIs, trades on.

Every budget plays all four seats of the same boards. Rows are appended, so an interrupted run resumes.

    .venv\\Scripts\\python.exe tools/turn_plan_match.py --boards 100 --out runs/turn_plans/screen.jsonl
"""
import argparse
from concurrent.futures import as_completed
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from catan.engine import Game
from catan.rl.evaluate import wilson
from catan.rl.portable import PortableModel
from catan.rl.search import TurnSearch
from catan.rl.trade_search_gate import SharedPlanner
from catan.rl.trading import TradeBot, room_moves
from catan.rl.train import worker_pool

BASE = "v7a-trader"  # The model without turn plans that docs/turn_plans.md measures against.
BUDGETS = {
    "tiny": dict(plan_limit=60, plan_keep=4, plan_worlds=3, plan_final=6),
    "small": dict(),
    # Chosen offline with turn_plan_budgets.py, before any game was played with it.
    "fast": dict(plan_limit=150, plan_keep=8, plan_worlds=3, plan_final=12, plan_errors=1.),
    "large": dict(plan_limit=400, plan_keep=10, plan_worlds=8, plan_final=32),
}


@lru_cache(None)
def build(name: str) -> TradeBot:
    model = PortableModel(ROOT / "checkpoints" / BASE / "hard.npz")
    search = model.search
    if name != "hard":
        search = TurnSearch(**asdict(search), **BUDGETS[name])
    bot = TradeBot(model.cpu_weights(), search, trade_search=model.trade_search,
                   trade_settings=model.trade_settings)
    bot.planner = SharedPlanner(bot.planner)
    return bot


def board(seed: int, names: list[str]) -> list[dict]:
    hard = build("hard")
    hard.planner.cache.clear()
    rows = []
    for name in names:
        bot = build(name)
        bot.planner.cache.clear()
        for seat in range(4):
            game, start = Game.new(4, seed=seed, player_trades=True), perf_counter()
            while not game.is_over:
                moves = room_moves(game)
                # Turn plans never change setup, so every budget shares the champion's opening.
                actor = bot if game.current_player == seat and game.state.turn else hard
                game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
            rows.append(dict(name=name, seed=seed, seat=seat, won=game.winner == seat,
                             vp=game.state.victory_points(seat), turns=game.state.turn,
                             seconds=round(perf_counter() - start, 2)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", default=",".join(BUDGETS))
    parser.add_argument("--boards", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2_410_000_000_000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = args.budgets.split(",")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in args.out.read_text().splitlines()] if args.out.exists() else []
    seen = {(r["seed"], r["name"]) for r in rows}
    with worker_pool(args.workers) as pool, args.out.open("a") as out:
        jobs = []
        for seed in range(args.seed, args.seed + args.boards):
            left = [n for n in names if (seed, n) not in seen]
            if left:
                jobs.append(pool.submit(board, seed, left))
        for job in as_completed(jobs):
            new = job.result()
            rows += new
            out.write("".join(json.dumps(r) + "\n" for r in new))
            out.flush()
    for name in names:
        games = [r for r in rows if r["name"] == name]
        by_board = {}
        for r in games:
            by_board[r["seed"]] = by_board.get(r["seed"], 0) + r["won"] / 4
        wins, x = sum(r["won"] for r in games), np.array(list(by_board.values()))
        low, high = wilson(wins, len(games))
        print(f"{name:7} {wins}/{len(games)} = {wins / len(games):.2%}  Wilson [{low:.2%}, {high:.2%}]  "
              f"by board +-{196 * x.std(ddof=1) / len(x) ** .5:.2f}  {np.mean([r['seconds'] for r in games]):.1f} s/game")


if __name__ == "__main__":
    main()
