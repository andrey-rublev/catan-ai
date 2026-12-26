"""Task 63. No production boards are played here."""
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
from time import time

import numpy as np
import pytest

from catan.engine import Game
from catan.rl.next63 import features, fit, probabilities
from catan.rl.trading import room_moves
from tools import next63 as run

TEST = 2_704_000_000_000


def test_fields_do_not_overlap():
    fields = []
    for plan in (run.FULL, run.SMOKE):
        for first, n in ((plan.train, plan.total_games), (plan.screen, plan.screen_boards),
                         (plan.match, plan.match_boards)):
            fields.append(range(first, first + n))
    ordered = sorted(fields, key=lambda field: field.start)
    assert all(a.stop <= b.start for a, b in zip(ordered, ordered[1:]))
    assert ordered[-1].stop < TEST
    assert run.FULL.match == 2_700_000_000_000 and run.FULL.match_boards == 2400


def test_public_features():
    game = Game.new(seed=TEST, player_trades=True)
    with pytest.raises(ValueError):
        features(game.state.public_view(0))
    while not game.state.turn:
        game.step(room_moves(game)[0])
    x = features(game.state.public_view(0))
    assert x.shape[0] == 4 and np.isfinite(x).all()
    for seat in range(4):
        np.testing.assert_array_equal(features(game.state.public_view(seat)), x)
    np.testing.assert_array_equal(x[:, -4:], np.eye(4))


def test_fit_units_permutation_and_gradient():
    x = np.random.default_rng(TEST + 1).normal(size=(100, 4, 6))
    x[:, :, -1] = 1
    y = x[:, :, 0].argmax(axis=1)
    w = fit(x, y)
    assert w[0] > 0 and w[-1] == 0
    p = probabilities(x, w)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(fit(x[:, ::-1] + 1, 3-y), w, atol=1e-10)
    centered = x - x.mean(axis=1, keepdims=True)
    gradient = ((p - np.eye(4)[y])[:, :, None] * x).sum(axis=(0, 1))
    np.testing.assert_allclose(gradient + 100 * w * (centered**2).mean(axis=(0, 1)), 0, atol=1e-6)


def test_thresholds_and_draws():
    row = dict(seats=[0, 1, 2, 3], winners=[None, 1, 1, 1])
    result = run.score([row] * 2304 + [dict(row, winners=[0, 1, 1, 1])] * 96)
    assert result["wins"] == 2496 and result["draws"] == 2304
    assert result["per_seat"] == [96, 2400, 0, 0]
    assert run.qualifies(result, False)
    assert not run.qualifies(result, True)
    for change in (dict(wins=2495), dict(games=9599), dict(board95=[.25, .3]), dict(wilson=[.25, .3])):
        assert not run.qualifies(result | change, False)


class FakePool:
    """Complete boards out of order to exercise deterministic replay."""
    def __init__(self):
        self.played = []

    def imap_unordered(self, job, seeds):
        self.pending = list(seeds)
        self.job = job
        return self

    def next(self, timeout):
        seed = self.pending.pop()
        self.played.append(seed)
        if not self.job.keywords["weights"]:
            return dict(seed=seed, x=np.eye(4).tolist(), winner=seed % 4)
        seats = list(self.job.keywords["seats"])
        return dict(seed=seed, seats=seats, winners=[None] * len(seats))


def test_resume_partial_rotation_and_lock(tmp_path):
    pool = FakePool()
    gather = lambda count, lock: run.collect(pool, tmp_path, Path(), "match", TEST + 100, count,
                                            time() + 60, lock, False, (1.,))
    gather(1, "fixed")
    saved = tmp_path / "match" / f"{TEST + 100}.json"
    before = saved.stat().st_mtime_ns
    rows = gather(3, "fixed")
    assert pool.played == [TEST+100, TEST+102, TEST+101]
    assert saved.stat().st_mtime_ns == before
    assert [r["seed"] for r in rows] == sorted(pool.played)
    with pytest.raises(ValueError, match="Mismatched"):
        gather(3, "changed")
    run.save(saved, json.loads(saved.read_bytes()) | dict(winners=[0]))
    with pytest.raises(ValueError, match="Incomplete"):
        gather(3, "fixed")


@pytest.mark.parametrize("smoke", [True, False])
def test_stop_and_restart(tmp_path, smoke):
    plan = run.Plan(TEST+200, TEST+300, TEST+400, 1, 2, 1, 1, smoke)
    pool, rule = FakePool(), dict(started=time())
    result = run.experiment(pool, tmp_path, Path(), plan, rule)
    assert not result["passed"]
    assert result["outcome"] == ("smoke" if smoke else "screen_missed")
    assert len(pool.played) == (4 if smoke else 2)
    assert ("match" in result) == smoke
    assert not list(tmp_path.rglob("*.tmp"))
    pool.played.clear()
    assert run.experiment(pool, tmp_path, Path(), plan, rule)["outcome"] == result["outcome"]
    assert not pool.played


def test_deadline(tmp_path, monkeypatch):
    pool = FakePool()
    rule = dict(started=time()-6*3600)
    result = run.experiment(pool, tmp_path, Path(), run.FULL, rule)
    assert result["outcome"] == "screen_timeout" and not result["passed"]

    def stalled(timeout):
        raise mp.TimeoutError

    monkeypatch.setattr(pool, "next", stalled)
    plan = replace(run.SMOKE, train=TEST + 500)
    result = run.experiment(pool, tmp_path, Path(), plan, dict(started=time()))
    assert result["outcome"] == "screen_timeout" and not result["passed"]


@pytest.mark.skipif(not run.CHECKPOINT.with_name("hard.npz").exists(), reason="local Hard export required")
def test_zero_model_reproduces_hard():
    path = run.CHECKPOINT.with_name("hard.npz")
    hard = run.bot(path)
    game = Game.new(seed=TEST + 600, player_trades=True)
    draft = game.clone()
    while not draft.state.turn:
        draft.step(room_moves(draft)[0])
    candidate = run.bot(path, (0.,) * features(draft.state.public_view(0)).shape[1])
    assert candidate.planner.config == hard.planner.config
    assert candidate.planner.config.plan_final == 48
    assert candidate.planner.main_policy is not None
    assert candidate.trader.negotiator is not None
    assert candidate.planner.opener.forecast_values is candidate.planner.weights
    while not game.state.turn:
        moves = room_moves(game)
        action = hard.act(game, moves)
        assert candidate.act(game, moves) == action
        game.step(action)
