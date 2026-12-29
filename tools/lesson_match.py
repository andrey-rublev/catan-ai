"""Do the values that the board network taught win games? One match, one look. Fixed before the first game:

  * One seat plays the stronger Hard of runs/settings-v11a with the values of tools/value_lesson.py, against three stronger
    Hards with their own values (v12). Trades on, nothing else differs.
  * 10,000 fresh boards x 4 seats. The expected effect is near half a point of win chance, and the 95% interval is about
    0.4 points wide on each side, so an effect of half a point is missed about one time in three.
  * It passes if the whole 95% interval, boards resampled, lies above 25%. The values then still need the release gate
    against today's Hard before they are installed.

    .venv\\Scripts\\python.exe -u tools/lesson_match.py --workers 26            resumes
    .venv\\Scripts\\python.exe -u tools/lesson_match.py --smoke --workers 4
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import settings_screen as S  # sets one thread for each process before NumPy is loaded

import numpy as np

import hard_values as hard
import value_refit as refit
from catan.rl import native
from catan.rl.evaluate import wilson
from catan.rl.rollout import check_values

LESSON, OUT = S.ROOT / "runs/value_lesson/value.npz", S.ROOT / "runs/lesson_match"
FIRST, BOARDS = 2_878_000_000_000, 10_000


def levels() -> tuple[int, ...]:
    """The settings of the stronger Hard."""
    return tuple(json.loads((S.OUT / "screen.json").read_text())["levels"])


@lru_cache(None)
def lesson(path: Path) -> dict:
    with np.load(path) as data:
        loaded = dict(data)
    check_values(loaded, S.model()[1])
    return loaded


def play(seed: int, path: Path) -> dict:
    chosen = levels()
    return dict(seed=seed, rows=[S.play([S.build(chosen, lesson(path) if p == seat else None) for p in range(4)], seed) == seat
                                 for seat in range(4)])


def match(first: int, boards: int, workers: int, out: Path, path: Path) -> dict:
    rows = refit.spread(range(first, first + boards), workers, out / "match.jsonl", play, path)
    wins = np.array([sum(row["rows"]) for row in rows]) / 4
    ids = np.random.default_rng(first).integers(boards, size=(10_000, boards))
    ci = np.percentile(np.concatenate([wins[part].mean(1) for part in np.split(ids, 100)]), [2.5, 97.5]).tolist()
    total = int(round(4 * wins.sum()))
    return dict(games=4 * boards, wins=total, rate=total / (4 * boards), by_board=ci, wilson=list(wilson(total, 4 * boards)), passed=ci[0] > .25)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    lesson(LESSON)
    out = OUT.with_name("lesson_match_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    first, boards = (FIRST + S.SMOKE, 4) if args.smoke else (FIRST, BOARDS)
    result = hard.step("result", match, first, boards, args.workers, out, LESSON, out=out)
    return 0 if result["passed"] or args.smoke else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
