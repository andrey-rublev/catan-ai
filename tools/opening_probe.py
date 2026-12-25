"""Does a more careful opening win more games for the Hard AI (v7a-turns)?

Only the first two settlements change. Fixed before the first game:
  * ``blend`` lets rivals answer with forecasts of their own (docs/rival_opening.md). With an older Hard AI it turned 68
    wins into losses and 105 losses into wins, but missed its gate by five wins. ``deep`` is the same with four finalists
    instead of three, every first pick forecast twice and every later pick four times.
  * One seat opens the new way and three Hard AIs play on, all four seats of each board. Each game is compared with the
    game in which that seat opens as usual. If both openings are equal, so are the games, and nothing is played.
  * PRIMARY: extra wins per 100 games, on 300 fresh boards. The better arm is worth a release gate if it gains at least 1.
    Choosing the better of two flatters it a little, so the gate must use new seeds.

    .venv\\Scripts\\python.exe tools/opening_probe.py --boards 300
"""
import argparse
from concurrent.futures import as_completed
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import Game
from catan.rl.draft import opening_scores
from catan.rl.forecast import _evaluate, _widen
from catan.rl.trade_search_gate import SharedPlanner
from catan.rl.trading import room_moves
from catan.rl.train import worker_pool
from turn_plan_match import build
from value_probe import clustered

SEED = 2_510_000_000_000
# Finalists that rivals answer, forecasts of a first pick, forecasts of a later pick.
ARMS = dict(blend=(3, 1, 1), deep=(4, 2, 4))


class Opener(SharedPlanner):
    arm = ARMS["blend"]

    def _opening(self, view, moves, rng, prior):
        finalists, first, later = self.arm
        rerank = view.setup_index < 3
        scores = opening_scores(view, moves, prior)
        sites = _widen(view, moves, np.argsort(-scores, kind="stable")[:7])
        rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
        start = rng.getstate()

        def forecast(sites, **how):
            rng.setstate(start)
            return np.mean([_evaluate(self, view, moves, rng, scores, sites, **how)
                            for _ in range(first if rerank else later)], axis=0)

        usual = forecast(sites)
        if not rerank:
            return moves[int(sites[usual.argmax()])]
        best = np.argsort(-usual, kind="stable")[:finalists]
        answered = forecast(sites[best], realistic=True)
        return moves[int(sites[best][(usual[best] + answered).argmax()])]


@lru_cache(None)
def opener(arm: str) -> Opener:
    bot = Opener(build("fast").planner)
    bot.arm = ARMS[arm]
    return bot


def finish(game: Game) -> int:
    hard = build("fast")
    while not game.is_over:
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else hard.act(game, moves))
    return game.winner


def draft(seed: int, seat: int = -1, bot: Opener | None = None) -> tuple[Game, list[int], float]:
    """The game after setup, its moves, and the longest time that ``bot`` thought."""
    game, hard, line, slowest = Game.new(4, seed=seed, player_trades=True), build("fast"), [], 0.
    while not game.state.turn:
        moves, start = room_moves(game), perf_counter()
        mine = game.current_player == seat
        line.append(moves[0] if len(moves) == 1 else (bot if mine else hard).act(game, moves))
        slowest = max(slowest, mine * (perf_counter() - start))
        game.step(line[-1])
    return game, line, slowest


def board(seed: int, arms: list[str]) -> dict:
    build("fast").planner.cache.clear()
    game, usual, _ = draft(seed)
    winner, rows, played = finish(game), [], {}
    for arm in arms:
        opener(arm).cache.clear()
        for seat in range(4):
            game, line, slowest = draft(seed, seat, opener(arm))
            key = tuple(line)
            if line != usual and key not in played:
                played[key] = finish(game)
            won = (played[key] if line != usual else winner) == seat
            rows.append(dict(arm=arm, seat=seat, changed=line != usual, won=won, usual=winner == seat, slowest=round(slowest, 2)))
    return dict(seed=seed, rows=rows)


def report(done: list[dict], arms: list[str]) -> dict:
    out = {}
    for arm in arms:
        rows = [(g["seed"], r) for g in done for r in g["rows"] if r["arm"] == arm]
        gain, width = clustered([100. * (r["won"] - r["usual"]) for _, r in rows], [s for s, _ in rows])
        better, worse = (sum(r["won"] - r["usual"] == x for _, r in rows) for x in (1, -1))
        out[arm] = dict(games=len(rows), changed=sum(r["changed"] for _, r in rows), better=better, worse=worse,
                        wins=sum(r["won"] for _, r in rows), gain_per_100=round(gain, 2), ci95=round(width, 2),
                        slowest_p95=float(np.quantile([r["slowest"] for _, r in rows], .95).round(2)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--boards", type=int, default=300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "openings" / "screen.jsonl")
    args = parser.parse_args()
    arms = args.arms.split(",")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(x) for x in args.out.read_text().splitlines()] if args.out.exists() else []
    seen = {g["seed"] for g in done}
    with worker_pool(args.workers) as pool, args.out.open("a") as out:
        jobs = [pool.submit(board, s, arms) for s in range(args.seed, args.seed + args.boards) if s not in seen]
        for job in as_completed(jobs):
            done.append(job.result())
            out.write(json.dumps(done[-1]) + "\n")
            out.flush()
    print(json.dumps(report(done, arms), indent=1))


if __name__ == "__main__":
    main()
