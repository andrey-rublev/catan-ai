"""The learner keeps today's shape, is taught by the judge and can be read back after a stop."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "tools")]

import numpy as np

import board_values as board
import value_lesson as lesson
import value_size as size
from catan.rl.encode import INPUT_SIZE

if not board.FLAT.exists():
    pytest.skip("Needs the networks in runs/", allow_module_level=True)


def positions(n: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 2, (n, INPUT_SIZE)).astype(np.float16)


def test_lessons_are_the_judges_answers_and_are_kept(tmp_path):
    obs, path = positions(5), tmp_path / "lessons.npy"
    torch.manual_seed(1)
    model = board.BoardNet(8, 1)
    got = lesson.lessons(model, obs, path)
    assert np.allclose(got, board.blend(board.judge(model, torch.from_numpy(obs)), lesson.flat(obs)), atol=1e-6)
    assert np.array_equal(lesson.lessons(None, obs, path), got)  # No judge needed the second time.


def test_a_learner_moves_towards_its_lessons_and_is_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(size, "BATCH", 8), monkeypatch.setattr(size, "PASSES", 2)
    obs = positions(64)
    target = np.full(64, .9, np.float32)
    weights, history = lesson.fit("fast", torch.from_numpy(obs), torch.from_numpy(target), dict(obs=obs, won=np.ones(64)), tmp_path)
    assert min(history) < history[0]
    assert {k: v.shape for k, v in weights.items()} == {k: v.shape for k, v in board.network(board.FLAT).items()}
    monkeypatch.setattr(size, "fit", None)  # A finished start is not trained again.
    again, same = lesson.fit("fast", None, None, None, tmp_path)
    assert same == history and all(np.array_equal(again[k], weights[k]) for k in weights)


def test_only_the_values_differ_in_the_match():
    import lesson_match as match
    if not (match.S.OUT / "screen.json").exists():
        pytest.skip("Needs the settings that won the screen")
    plain, taught = match.S.build(match.levels()), match.S.build(match.levels(), match.lesson(board.FLAT))
    assert plain.planner.config == taught.planner.config and plain.negotiator.policy == taught.negotiator.policy
    assert all(np.array_equal(plain.planner.weights[k], v) for k, v in taught.planner.weights.items())  # FLAT is v12 itself.
    other = {k: v + 1 for k, v in match.lesson(board.FLAT).items()}
    assert match.S.build(match.levels(), other).planner.weights is other
