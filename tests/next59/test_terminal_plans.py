"""Outcome, serving and recovery checks. No production games."""
from pathlib import Path
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl import native
from catan.rl.search import SearchBot, TurnSearch
from catan.rl.turn_plans import Usual, evaluate
from tools import next59 as run
from tools import next59_search as search

PORTABLE = run.ROOT / "checkpoints/v11a-turns/hard.npz"


def test_finish_uses_only_actual_winners(monkeypatch):
    class View:
        player, max_turns = 2, 150

    def fake(view, lines, count, rng, end, *, merge):
        assert end > view.max_turns and merge and count == 2
        assert lines == [((A.END_TURN,), False), ((), True), ((A.BUY_DEV,), True)]
        return [[0, 0, 2], [0, 1, 2]], [[2, -2, -1], [0, 2, 1]], []

    monkeypatch.setattr(native, "sampled", fake)
    arms = [Usual(A.END_TURN), (), (A.BUY_DEV,)]
    np.testing.assert_equal(search.finishes(View(), arms, 2, Random(5)), [[1, 1, 0], [0, 1, 0]])
    monkeypatch.setattr(native, "sampled", lambda *a, **k: ([], [], [1]))
    with pytest.raises(RuntimeError, match="Nonterminal"):
        search.finishes(View(), arms, 2, Random(5))


def test_paired_error_and_lead():
    cfg = TurnSearch(adaptive=True, draft=True, balanced_opening=True, endgame=True, plan_errors=1.)
    usual = Usual(A.BUY_DEV)
    final = search.Final([usual, ()], np.array([[.1, .11], [.8, .81]]),
                         np.array([[0., 1.], [1., 0.]]), np.array([[.1, .2], [.8, .9]]))
    assert final.pick(cfg, 0) == ()
    assert final.pick(cfg, .5) is usual  # uncertain, near-tied
    final.long = np.array([[0., 1.], [0., 1.]])
    assert search.action(final.pick(cfg, .5)) == A.END_TURN
    final.long = final.short = np.array([[0., .005], [.4, .405]])
    assert final.pick(cfg, .5) is usual  # below absolute lead despite tiny paired error


@pytest.mark.skipif(native._LIB is None, reason="Optional native library absent")
def test_paired_finishes_agree_with_python(monkeypatch):
    game, bot = Game.new(4, seed=429), HeuristicBot()
    while game.state.phase != Phase.MAIN or len(game.legal_actions()) < 2:
        game.step(bot.act(game, game.legal_actions()))
    view = game.state.public_view(game.current_player)
    arms = [Usual(A.END_TURN), (), Usual(next(i for i in game.legal_actions() if i != A.END_TURN))]
    actual = search.finishes(view, arms, 8, Random(9))
    monkeypatch.setattr(native, "_LIB", None)
    expected = evaluate(SearchBot({}), view, arms, 8, Random(9), view.max_turns + 1)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(native._LIB is None or not PORTABLE.exists(), reason="Optional model or library absent")
def test_served_choice_matches_instrumented_final():
    hard = search.make_bot(PORTABLE, "huge")
    candidate = search.make_bot(PORTABLE, "fast", .5)
    planner = candidate.planner
    assert candidate.negotiator.bot is planner
    assert hard.planner.config.plan_final == 64 and planner.config.plan_final == 16
    assert search.make_bot(PORTABLE, "fast").planner.config.plan_limit == 150
    for net in ("main_policy", "weights"):
        np.testing.assert_array_equal(getattr(planner, net)["first.weight"],
                                      getattr(hard.planner, net)["first.weight"])
    game, bot = Game.new(4, seed=859), HeuristicBot()
    tested = 0
    while not game.is_over:
        moves = game.legal_actions()
        view = game.state.public_view(game.current_player)
        if view.phase == Phase.MAIN and len(moves) > 1 and search.late(view):
            final = planner.final(view, moves, control=True)
            if isinstance(final, search.Final):
                chosen = search.action(final.pick(planner.config, .5))
                assert chosen in moves and chosen == candidate.act(game, moves)
                assert game.state.public_view(game.current_player) == view
                tested += 1
                if tested == 4:
                    break
        game.step(bot.act(game, moves))
    assert tested == 4


def test_fit_and_match_rules():
    zero = dict(turns=1, finals=1, changes=[0]*3, gains=[0]*3)
    flat = run.select([zero, zero], search.WEIGHTS)
    assert not flat["positive"] and not flat["clear"]
    better = dict(zero, changes=[1]*3, gains=[-1, 12, 12])
    result = run.select([better, better], search.WEIGHTS)
    assert result["weight"] == .5 and result["clear"]
    assert result["estimates"][1]["mean"] == 12 / 1024
    def report(wins):
        rows = [dict(seats=list(range(4)), winners=[i if 4*j+i < wins else None for i in range(4)])
                for j in range(1200)]
        return run.score(rows)
    assert not run.verdict(report(1271))
    passed = report(1272)
    assert run.verdict(passed)
    assert not run.verdict(dict(passed, games=4799))
    assert not run.verdict(dict(passed, wilson=[.25, .3]))


def test_resume_and_reject_changed_inputs(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    rule = dict(budget="fast")
    run.freeze(tmp_path, rule)
    calls = []

    def fake(path, budget, seed, param):
        calls.append(seed)
        return dict(seed=seed, winners=[0, 1, 2, 3])

    with ThreadPoolExecutor(1) as pool:
        args = pool, tmp_path / "games", fake, PORTABLE, "fast", 123
        run.collect(*args, 1, .5)
        run.freeze(tmp_path, rule)
        rows = run.collect(*args, 2, .5)
        assert calls == [123, 124] and [r["seed"] for r in rows] == calls
        with pytest.raises(ValueError, match="Wrong board"):
            run.collect(*args, 2, .25)
    with pytest.raises(ValueError, match="changed"):
        run.freeze(tmp_path, dict(budget="huge"))


@pytest.mark.parametrize("gain,wins,expected", [(0, 0, ["fit"]), (1, 305, ["fit", "screen"]),
                                                (1, 306, ["fit", "screen", "match"])])
def test_stop_before_match(monkeypatch, tmp_path, gain, wins, expected):
    stages = []

    def fake(pool, folder, job, path, budget, start, n, param):
        stages.append(folder.name)
        if folder.name == "fit":
            return [dict(gains=[gain]*3, changes=[1]*3, turns=1, finals=1)]*n
        assert param == .25
        if folder.name == "match":
            assert start == 2_650_000_000_000 and n == 1200
            return [dict(seats=list(range(4)), winners=[0, 1, 2, 3])]*n
        return [dict(seats=list(range(4)), winners=[i if 4*j+i < wins else None for i in range(4)])
                for j in range(n)]

    monkeypatch.setattr(run, "collect", fake)
    result = run.run(tmp_path, PORTABLE, "huge", 1, "run")
    assert stages == expected
    assert result["passed"] == ("match" in stages)


def test_short_smoke_cannot_count_as_a_match():
    rows = [dict(seats=[2], winners=[2]), dict(seats=[3], winners=[3])]
    with pytest.raises(ValueError, match="rotation"):
        run.score(rows)
    report = run.score(rows, smoke=True)
    assert report["wins"] == report["games"] == 2
    assert not run.verdict(report)
