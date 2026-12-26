"""Opening forecasts remember picks and tables, and run in one call to the library. Nothing about the choice may change."""
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl import forecast, native
from catan.rl.draft import _tables, opening_scores
from catan.rl.encode import encode
from catan.rl.search import JointSearch, OpeningSearch, SearchBot

needs_library = pytest.mark.skipif(native._LIB is None, reason="Run python -m catan.rl.native")
SMALL = dict(draft=True, adaptive=True, endgame=True, finalists=2)
SETTINGS = [JointSearch(balanced_opening=True, **SMALL),
            OpeningSearch(balanced_opening="rival_blend", first_forecasts=2, later_forecasts=2, **SMALL)]


def small_bot(config: JointSearch) -> SearchBot:
    from catan.rl.model import PolicyValue
    return SearchBot(PolicyValue(8, 1).cpu_weights(), config)


def after_draft(seed: int) -> Game:
    game, rng = Game.new(4, seed=seed), Random(seed)
    while game.state.turn == 0:
        game.step(rng.choice(game.legal_actions()))
    return game


@needs_library
def test_one_call_equals_one_rollout_per_path_in_python():
    rng = Random(5)
    bot, finished = SearchBot({}), 0
    for seed in range(30):
        game, p = after_draft(seed), seed % 4
        end = 13 + p if seed % 3 else 200  # The long ones reach the end of the game.
        seeds = [0, 1, 2**32, *(rng.getrandbits(128) for _ in range(5))]
        paths = [[rng.randrange(36) for _ in range(end + 4)] for _ in seeds]
        before = native._pack_state(game.state)
        winners, rows = native.scripted(game, seeds, paths, p, end)
        assert native._pack_state(game.state) == before
        rows = iter(rows)
        for number, path, winner in zip(seeds, paths, winners):
            sim = game.clone()
            sim.state.rng.seed(number)
            sim.state.rng.shuffle(sim.state.dev_deck)
            bot._advance(sim, p, end, forecast._Dice(path))
            if sim.is_over:
                finished += 1
                assert winner == (-1 if sim.winner is None else sim.winner)
            else:
                assert winner == -2
                np.testing.assert_array_equal(next(rows), encode(sim.state.public_view(p)).flat())
        assert next(rows, None) is None
    assert finished > 20


@needs_library
def test_bad_dice_never_reach_the_library():
    game = after_draft(1)
    for paths in ([[0] * 5], [[36] * 20], [[-1] * 20], [[0] * 20, [0] * 19], []):
        with pytest.raises((ValueError, IndexError)):
            native.scripted(game, [1] * max(1, len(paths)), paths, 0, 13)


@pytest.mark.parametrize("config", SETTINGS)
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=needs_library)])
def test_remembered_picks_change_nothing(config, compiled, monkeypatch):
    class Forgetful(forecast.Drafts):
        def step(self, game, actor, role):
            self.moves.clear()
            return super().step(game, actor, role)

    if not compiled:
        monkeypatch.setattr(native, "_LIB", None)
    kept, original = [], forecast._evaluate

    def record(*args, **options):
        estimates = original(*args, **options)
        if not options.get("reply"):  # Forgetting means repeating the forecasts inside a forecast.
            kept.append(estimates)
        return estimates

    monkeypatch.setattr(forecast, "_evaluate", record)
    bot, plain = small_bot(config), small_bot(config)
    plain.weights = bot.weights
    game = Game.new(4, seed=77)
    while game.state.turn == 0:
        # Without the library a first pick takes seconds, and later picks use the same code.
        slow = not compiled and game.state.setup_index < 3
        moves = game.legal_actions()
        if game.state.phase == Phase.SETUP_ROAD or slow:
            game.step(HeuristicBot().act(game, moves))
            continue
        kept.clear()
        move = bot.act(game, moves)
        estimates = [x.tolist() for x in kept]
        kept.clear()
        with monkeypatch.context() as patch:
            patch.setattr(forecast, "Drafts", Forgetful)
            plain.drafts = None
            assert plain.act(game, moves) == move
        assert [x.tolist() for x in kept] == estimates and estimates
        game.step(move)
    assert len(bot.drafts.moves) > 10


def test_other_settings_or_another_board_start_afresh():
    bot = small_bot(SETTINGS[0])
    view = Game.new(4, seed=3).state.public_view(0)
    first = forecast.Drafts.of(bot, view)
    assert forecast.Drafts.of(bot, view) is first
    bot.config = replace(bot.config, seed=1)
    second = forecast.Drafts.of(bot, view)
    assert second is not first
    assert forecast.Drafts.of(bot, Game.new(4, seed=4).state.public_view(0)) is not second


def test_a_rival_of_another_kind_is_asked_every_time():
    class Fickle(HeuristicBot):
        asked = 0

        def act(self, game, legal_actions):
            self.asked += 1
            return legal_actions[self.asked % len(legal_actions)]

    game, rival = Game.new(4, seed=3), Fickle()
    drafts = forecast.Drafts.of(small_bot(SETTINGS[0]), game.state.public_view(0))
    moves = {drafts.step(game.clone(), rival, "heuristic") for _ in range(3)}
    assert rival.asked == 3 and len(moves) == 3 and not drafts.moves


def test_shared_tables_survive_every_use():
    game = Game.new(4, seed=9)
    view, moves = game.state.public_view(0), game.legal_actions()
    prior = dict.fromkeys(moves, 0.)
    usual = opening_scores(view, moves, prior)
    for economy, connect in ((True, False), (False, True), (True, True)):
        opening_scores(view, moves, prior, economy=economy, connect=connect)
    np.testing.assert_array_equal(opening_scores(view, moves, prior), usual)
    _tables.cache_clear()
    np.testing.assert_array_equal(opening_scores(view, moves, prior), usual)
    with pytest.raises(ValueError, match="read-only"):
        _tables(view.board).value[0] = 0
