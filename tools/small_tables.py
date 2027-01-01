"""Are Hard and Expert stronger than Medium at tables of two and three? They play with empty seats (catan/rl/empty_seats.py).

Fixed before the first game of the full run:
  * One seat plays the tried AI, the others Medium, which plays and advises there today. Trades on. Every board once from each seat.
  * Arms: Hard with its own opening, Hard with Medium's opening, Expert with its own opening, at tables of three and two.
  * 2,000 boards for each arm and table, the same boards for all arms of a table: 6,000 games at three seats, 4,000 at two.
  * An AI may replace Medium at a table if the whole 95% interval, boards resampled, lies above an equal share of the wins.
    Between two openings, the better one is used if the interval of the paired difference leaves out 0. Otherwise its own.

    .venv\\Scripts\\python.exe -u tools/small_tables.py --workers 26           resumes
    .venv\\Scripts\\python.exe -u tools/small_tables.py --smoke --workers 2
"""
import argparse
from functools import lru_cache
import json
import sys

import settings_screen as S  # sets one thread for each process before NumPy is loaded

import numpy as np

import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.empty_seats import EmptySeats
from catan.rl.trading import room_moves
from catan.rl.train import save_json
from catan.server.policies import Policy

OUT, FIRST, BOARDS = S.ROOT / "runs/small_tables", 2_905_000_000_000, 2000
ARMS = dict(hard=("neural", True), hard_medium_opening=("neural", False), expert=("expert", True))


@lru_cache(None)
def medium(seat: int):
    return Policy("heuristic", None, trades=True).bot


@lru_cache(None)
def tried(arm: str) -> EmptySeats:
    kind, own = ARMS[arm]
    policy = Policy(kind, None, trades=True)
    if policy.kind != kind:
        raise SystemExit(f"{kind} did not load")
    return EmptySeats(policy.bot, None if own else medium(9))


def play(seed: int, arm: str, n: int) -> dict:
    rows = []
    for seat in range(n):
        game = Game.new(n, seed=seed, player_trades=True)
        while not game.is_over:
            moves, p = room_moves(game), game.current_player
            game.step(moves[0] if len(moves) == 1 else (tried(arm) if p == seat else medium(p)).act(game, moves))
        rows.append(game.winner == seat)
    return dict(seed=seed, rows=rows)


def interval(x: np.ndarray) -> list[float]:
    ids = np.random.default_rng(5).integers(len(x), size=(10_000, len(x)))
    return np.percentile(x[ids].mean(1), [2.5, 97.5]).round(4).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    out = OUT.with_name(OUT.name + "_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    boards, report = 2 if args.smoke else BOARDS, {}
    for n in (3, 2):
        first, wins = FIRST + n * 10_000_000 + (S.SMOKE if args.smoke else 0), {}
        for arm in ARMS:
            rows = refit.spread(range(first, first + boards), args.workers, out / f"{arm}-{n}.jsonl", play, arm, n)
            wins[arm] = np.array([np.mean(r["rows"]) for r in sorted(rows, key=lambda r: r["seed"])])
            ci = interval(wins[arm])
            report[f"{arm}-{n}"] = dict(games=n * boards, rate=round(float(wins[arm].mean()), 4), ci=ci, equal=round(1 / n, 4), passed=ci[0] > 1 / n)
            print(arm, n, report[f"{arm}-{n}"], flush=True)
        for name, a, b in (("own minus Medium's opening", "hard", "hard_medium_opening"), ("Expert minus Hard", "expert", "hard")):
            d = wins[a] - wins[b]
            report[f"{name}-{n}"] = dict(lead=round(float(d.mean()), 4), ci=interval(d))
            print(name, n, report[f"{name}-{n}"], flush=True)
    save_json(report, out / "result.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
