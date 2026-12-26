"""Compiled rollouts must be indistinguishable from the Python ones."""
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl import native
from catan.rl.encode import INPUT_SIZE, encode
from catan.rl.fast_rollout import advance
from catan.rl.search import JointSearch, SearchBot, TurnSearch, determinize
from catan.rl.turn_plans import Usual, _reach, evaluate, plans, play, reached

needs_library = pytest.mark.skipif(native._LIB is None, reason="Run python -m catan.rl.native first")


def positions(seeds, every, noise=.3):
    """Non-forced positions after setup. Random moves mixed in bring up rare hands, cards and road shapes."""
    bot, count = HeuristicBot(), 0
    for seed in seeds:
        game, rng = Game.new(4, seed=seed, max_turns=60 if seed % 4 == 0 else 500), Random(seed)
        while not game.is_over:
            moves = game.legal_actions()
            if game.state.phase > Phase.SETUP_ROAD and len(moves) > 1:
                count += 1
                if count % every == 0:
                    yield count, game, moves
            game.step(rng.choice(moves) if rng.random() < noise else bot.act(game, moves))


def finish(game, line, close, steals, dice, p, end):
    """The Python path: position after the arm, winner, and features for every seat."""
    sim = game.clone(share_rng=True)
    sim.state.rng, rolls = Random(0), Random(0)
    sim.state.rng.setstate(steals), rolls.setstate(dice)
    for move in line:
        if sim.is_over:  # A bought point can win early, as in turn_plans.play.
            break
        if move == A.ROLL:
            sim.state.rng, rolls = rolls, sim.state.rng
            sim.step(move)
            sim.state.rng, rolls = rolls, sim.state.rng
        else:
            sim.step(move)
    if close:
        play(sim, ())
    turn = reached(sim)
    advance(sim, HeuristicBot(), p, end, rolls)
    if sim.is_over:
        return turn, -1 if sim.winner is None else sim.winner, None
    return turn, -2, np.stack([encode(sim.state.public_view(q)).flat() for q in range(4)])


@needs_library
def test_every_rollout_matches_python():
    phases, winners, repeats = set(), set(), 0
    for n, game, moves in positions(range(24), 9):
        p, turn = game.current_player, game.state.turn
        arms = [((move,), False) for move in Random(n).sample(moves, min(6, len(moves)))]
        if game.state.phase == Phase.MAIN:
            found = plans(game.state.public_view(p), 60)
            arms += [(line, True) for line in Random(n).sample(found, min(12, len(found)))]
        steals, dice = Random(n).getstate(), Random(-n).getstate()
        # Short rollouts as in play, and some to the end of the game.
        end = turn + (4 if n % 5 else 1000)
        before = game.state.public_view(p)
        same, results, rows = native.rollouts(game, arms, steals, dice, p, end, seats=range(4), merge=True)
        assert game.state.public_view(p) == before
        first, at = {}, 0
        for j, (line, close) in enumerate(arms):
            turn_end, winner, features = finish(game, line, close, steals, dice, p, end)
            assert same[j] == first.setdefault(turn_end, j)
            if same[j] != j:
                repeats += 1
                continue
            assert results[j] == winner, (n, line)
            winners.add(winner)
            if features is not None:
                np.testing.assert_array_equal(rows[at:at + 4], features)
                at += 4
        assert len(rows) == at
        phases.add(game.state.phase)
    assert phases == {Phase.PRE_ROLL, Phase.DISCARD, Phase.ROBBER, Phase.MAIN, Phase.FREE_ROAD}
    assert winners == {-2, -1, 0, 1, 2, 3} and repeats


@needs_library
def test_every_dealt_world_matches_determinize():
    """Many deals per position, and arms that depend on the hidden cards: steals, monopolies, bought cards, whole games."""
    phases, seen = set(), 0
    for n, game, moves in positions(range(24, 40), 7):
        if game.state.turn < 2:
            continue
        p, view = game.current_player, game.state.public_view(game.current_player)
        arms = [((move,), False) for move in Random(n).sample(moves, min(4, len(moves)))]
        end = view.turn + (4 if n % 3 else 1000)
        ours, theirs = Random(n), Random(n)
        same, winners, rows = native.sampled(view, arms, 3, ours, end)
        at = 0
        for w in range(3):
            world = determinize(view, theirs)
            dice = Random(theirs.getrandbits(128)).getstate()
            _, expected, features = native.rollouts(world, arms, world.state.rng.getstate(), dice, p, end)
            assert winners[w] == expected
            np.testing.assert_array_equal(rows[at:at + len(features)], features)
            at += len(features)
        assert at == len(rows) and ours.getstate() == theirs.getstate()
        phases.add(view.phase)
        seen += 1
    assert seen > 300 and len(phases) == 5


@needs_library
def test_listed_turns_match_python():
    """Same plans in the same order and the same inputs, at several limits, with free roads, plenty and won games."""
    sizes, kinds, ends, count = [], set(), set(), 0
    for n, game, moves in positions(range(40, 76), 5):
        if game.state.phase != Phase.MAIN or game.state.turn < 2:
            continue
        view = game.state.public_view(game.current_player)
        limit, depth = (400, 4) if n % 3 == 0 else (2 + n % 90, 1 + n % 4)
        expected = _reach(view, limit, depth)
        found, rows = native.turns(view, limit, depth)
        assert found == [plan for plan, _ in expected]
        np.testing.assert_array_equal(rows, np.stack([encode(sim.state.public_view(view.player)).flat() for _, sim in expected]))
        sizes.append(len(found))
        kinds |= {A.decode(move).kind for plan in found for move in plan}
        ends |= {sim.state.phase for _, sim in expected}
        count += 1
    assert count > 500 and max(sizes) == 400 and ends == {Phase.MAIN, Phase.OVER}
    K = A.ActionType
    assert kinds == {K.BUY_DEV, K.PLAY_ROAD_BUILDING, K.BUILD_ROAD, K.BUILD_SETTLEMENT, K.BUILD_CITY, K.PLAY_YEAR_OF_PLENTY,
                     K.TRADE}


@needs_library
def test_the_search_decides_the_same_with_and_without_the_library(monkeypatch):
    from catan.rl.model import PolicyValue

    common = dict(draft=True, adaptive=True, balanced_opening="rival_blend", endgame=True)
    bot = SearchBot(PolicyValue(16, 1).cpu_weights(), TurnSearch(**common, plan_lead=0., plan_errors=.1))
    decided = []
    for n, game, moves in positions(range(6), 23):
        if len(decided) >= 40:
            break
        fast = bot.act(game, moves)
        with monkeypatch.context() as patch:
            patch.setattr(native, "_LIB", None)
            assert bot.act(game, moves) == fast
        decided.append(fast)
        if game.state.phase == Phase.MAIN:
            view = game.state.public_view(game.current_player)
            arms = [Usual(moves[0]), *plans(view, 9)]
            values = evaluate(bot, view, arms, 3, Random(n), view.turn + 4)
            with monkeypatch.context() as patch:
                patch.setattr(native, "_LIB", None)
                np.testing.assert_array_equal(evaluate(bot, view, arms, 3, Random(n), view.turn + 4), values)
    assert len(decided) == 40 and len(set(decided)) > 10


@needs_library
def test_openings_with_scripted_dice_match_python(monkeypatch):
    from catan.rl.model import PolicyValue

    bot = SearchBot(PolicyValue(16, 1).cpu_weights(), JointSearch(draft=True, adaptive=True, endgame=True,
                                                                 balanced_opening="rival_blend", finalists=2))
    from catan.rl import forecast
    kept = []
    original = forecast._evaluate
    monkeypatch.setattr(forecast, "_evaluate", lambda *a, **k: kept.append(original(*a, **k)) or kept[-1])
    for seed in range(2):
        game = Game.new(4, seed=seed)
        while game.state.turn == 0:
            moves, estimates = game.legal_actions(), []
            for lib in (native._LIB, None):
                kept.clear()
                bot.drafts = None  # or the second pass would skip the forecasts inside a forecast
                with monkeypatch.context() as patch:
                    patch.setattr(native, "_LIB", lib)
                    move = bot.act(game, moves)
                estimates.append((move, [x.tolist() for x in kept]))
            assert estimates[0] == estimates[1]
            game.step(move)


@needs_library
def test_limits_and_layout():
    assert native._LIB.packed_size() == len(native._pack_state(Game.new(4, seed=1).state))
    _, game, moves = next(positions([1], 5))
    state = Random(0).getstate()
    with pytest.raises(ValueError, match="64"):
        native.rollouts(game, [((), False)] * 65, state, state, 0, 9)
    with pytest.raises(ValueError, match="dice"):
        native.rollouts(game, [((), False)], state, [0] * 4, game.state.turn_player, game.state.turn + 4)
    _, _, rows = native.rollouts(game, [((), False)], state, state, game.current_player, game.state.turn + 4)
    assert rows.shape[1] == INPUT_SIZE


def test_without_the_library_python_plays(monkeypatch, tmp_path):
    from catan.rl.model import PolicyValue

    bot = SearchBot(PolicyValue(8).cpu_weights(), JointSearch(draft=True, adaptive=True, balanced_opening=True, endgame=True))
    monkeypatch.setattr(native, "_LIB", None)
    assert not native.ready(bot)
    assert native._open(tmp_path / "missing.dll") is None
    (tmp_path / "broken.dll").write_bytes(b"not a library")
    assert native._open(tmp_path / "broken.dll") is None


@needs_library
def test_another_policy_is_not_compiled(monkeypatch):
    from catan.rl.model import PolicyValue

    class Other(HeuristicBot):
        pass

    bot = SearchBot(PolicyValue(8).cpu_weights(), JointSearch(draft=True, adaptive=True, balanced_opening=True, endgame=True))
    assert native.ready(bot)
    bot.fast = Other()
    assert not native.ready(bot)
    # A library from another version of the source is ignored.
    monkeypatch.setattr(native, "_digest", lambda: "0" * 16)
    assert native._open(native.LIBRARY) is None
