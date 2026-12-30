"""The second match of tools/lesson_match.py: who plays with which values."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import lesson_match as M


def table(monkeypatch, *paths):
    """The values at each seat, for the four games of one board. Seat 0 wins them all."""
    seen = []
    monkeypatch.setattr(M, "levels", lambda: ())
    monkeypatch.setattr(M, "lesson", lambda path: path)
    monkeypatch.setattr(M.S, "build", lambda levels, values=None: values)
    monkeypatch.setattr(M.S, "play", lambda bots, seed: seen.append(bots) or 0)
    return M.play(5, *paths), seen


def test_the_new_values_take_each_seat_once_against_the_next_hard(monkeypatch):
    row, seen = table(monkeypatch, "new", "next")
    assert row == dict(seed=5, rows=[True, False, False, False])
    assert seen == [["new" if p == seat else "next" for p in range(4)] for seat in range(4)]


def test_the_first_match_is_unchanged(monkeypatch):
    _, seen = table(monkeypatch, "new")
    assert seen == [["new" if p == seat else None for p in range(4)] for seat in range(4)]


def test_the_matches_share_no_boards():
    spans = [range(first + shift, first + shift + M.BOARDS) for first in (M.FIRST, M.TEACHER_FIRST) for shift in (0, M.S.SMOKE)]
    assert all(a.stop <= b.start or b.stop <= a.start for i, a in enumerate(spans) for b in spans[:i])
