"""Do the values that the board network taught win games? One match, one look. Fixed before the first game:

  * One seat plays the stronger Hard of runs/settings-v11a with the values of tools/value_lesson.py, against three stronger
    Hards with their own values (v12). Trades on, nothing else differs.
  * 10,000 fresh boards x 4 seats. The expected effect is near half a point of win chance, and the 95% interval is about
    0.4 points wide on each side, so an effect of half a point is missed about one time in three.
  * It passes if the whole 95% interval, boards resampled, lies above 25%. The values then still need the release gate
    against today's Hard before they are installed.

The second match, --teacher, has the same rule and size on boards of its own: the values of tools/board_teacher.py against
three of the next Hard, which has the values that won the first match (runs/settings-lesson). Fixed before its first game too.

    .venv\\Scripts\\python.exe -u tools/lesson_match.py --workers 26            resumes
    .venv\\Scripts\\python.exe -u tools/lesson_match.py --teacher --workers 26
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
TEACHER, TEACHER_OUT, TEACHER_FIRST = S.ROOT / "runs/board_teacher/value.npz", S.ROOT / "runs/teacher_match", 2_883_000_000_000


def levels() -> tuple[int, ...]:
    """The settings of the stronger Hard."""
    return tuple(json.loads((S.OUT / "screen.json").read_text())["levels"])


@lru_cache(None)
def lesson(path: Path) -> dict:
    with np.load(path) as data:
        loaded = dict(data)
    check_values(loaded, S.model()[1])
    return loaded


def play(seed: int, path: Path, rivals: Path | None = None) -> dict:
    """``rivals`` holds the values of the other three. Without it they keep their own."""
    chosen, theirs = levels(), rivals and lesson(rivals)
    return dict(seed=seed, rows=[S.play([S.build(chosen, lesson(path) if p == seat else theirs) for p in range(4)], seed) == seat
                                 for seat in range(4)])


def match(first: int, boards: int, workers: int, out: Path, path: Path, rivals: Path | None = None) -> dict:
    rows = refit.spread(range(first, first + boards), workers, out / "match.jsonl", play, path, rivals)
    wins = np.array([sum(row["rows"]) for row in rows]) / 4
    ids = np.random.default_rng(first).integers(boards, size=(10_000, boards))
    ci = np.percentile(np.concatenate([wins[part].mean(1) for part in np.split(ids, 100)]), [2.5, 97.5]).tolist()
    total = int(round(4 * wins.sum()))
    return dict(games=4 * boards, wins=total, rate=total / (4 * boards), by_board=ci, wilson=list(wilson(total, 4 * boards)), passed=ci[0] > .25)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--teacher", action="store_true", help="the second match")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    path, rivals, out, start = (TEACHER, LESSON, TEACHER_OUT, TEACHER_FIRST) if args.teacher else (LESSON, None, OUT, FIRST)
    [lesson(p) for p in (path, rivals) if p]
    out = out.with_name(out.name + "_smoke") if args.smoke else out
    out.mkdir(parents=True, exist_ok=True)
    first, boards = (start + S.SMOKE, 4) if args.smoke else (start, BOARDS)
    result = hard.step("result", match, first, boards, args.workers, out, path, rivals, out=out)
    return 0 if result["passed"] or args.smoke else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
