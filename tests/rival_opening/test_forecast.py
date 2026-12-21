from dataclasses import asdict, replace
from random import Random

import numpy as np
import pytest
import torch

from catan.engine import Game, Phase
from catan.rl import forecast
from catan.rl.model import PolicyValue
from catan.rl.rival_audit import BASE, PRESETS, _PairedBot
from catan.rl.search import SearchBot, SearchConfig
from catan.rl.v6_search import choose


@pytest.fixture
def weights() -> dict:
    torch.manual_seed(34)
    return PolicyValue(12).cpu_weights()


def position(index: int) -> Game:
    game = Game.new(seed=95)
    while game.state.setup_index < index:
        game.step(game.legal_actions()[0])
    return game


def test_modes_are_explicit() -> None:
    for config in PRESETS.values():
        assert replace(config, balanced_opening=True) == BASE
        assert SearchConfig(**asdict(config)) == config
    with pytest.raises(ValueError):
        SearchConfig(balanced_opening="rival")


@pytest.mark.parametrize("mode", [False, True, "light_prior"])
def test_original_forecasts_match_v6(weights: dict, mode: str | bool) -> None:
    bot = SearchBot(weights, replace(BASE, balanced_opening=mode))
    for index in (1, 6):
        game = position(index)
        moves = game.legal_actions()
        assert bot.act(game, moves) == choose(bot, game, moves, True).action


def test_paired_choices_and_private_state(weights: dict) -> None:
    game = position(2)
    moves = game.legal_actions()
    before = game.state.public_view(2)
    state = game.state.rng.getstate()
    paired = _PairedBot(weights, PRESETS["rival_full"])
    assert paired.act(game, moves) == SearchBot(weights, BASE).act(game, moves)
    assert game.state.public_view(2) == before
    assert game.state.rng.getstate() == state
    game.state.rng.seed(738)
    game.state.dev_deck.reverse()
    for name, config in PRESETS.items():
        action = SearchBot(weights, config).act(game, moves)
        assert action in moves and action == paired.options[name]


def test_bounded_prefix_once_per_finalist(weights: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = forecast._ReplyBot._opening

    def record(self, view, moves, rng, prior):
        calls.append((view.player, view.setup_index))
        assert self.config.balanced_opening is True
        return original(self, view, moves, rng, prior)

    monkeypatch.setattr(forecast._ReplyBot, "_opening", record)
    game = position(2)
    bot = SearchBot(weights, PRESETS["rival_blend"])
    bot.act(game, game.legal_actions())
    assert calls == [(3, 3), (3, 4), (2, 5)] * 3
    calls.clear()
    champion = SearchBot(weights, BASE)
    while game.state.turn == 0:
        moves = game.legal_actions()
        move = champion.act(game, moves)
        if game.state.phase == Phase.SETUP_ROAD or game.state.setup_index >= 3:
            assert bot.act(game, moves) == move
        game.step(move)
    assert not calls


def test_finalist_order_blend_and_shared_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    game = position(0)
    moves = game.legal_actions()
    view = game.state.public_view(0)
    draws = []

    def evaluate(bot, view, moves, rng, scores, shortlist, **kwargs):
        draws.append(rng.getrandbits(128))
        if kwargs.get("realistic"):
            assert list(shortlist) == [2, 5, 4]
            return np.array([0., .8, .9])
        assert len(shortlist) == 10
        return np.array([0., 0., .9, 0., .1, .7, 0., 0., 0., 0.])

    monkeypatch.setattr(forecast, "_evaluate", evaluate)
    monkeypatch.setattr(forecast, "opening_scores", lambda *_: -np.arange(len(moves)))
    options = forecast.opening_options(SearchBot({}, PRESETS["rival_full"]), view, moves,
                                       Random(0), {})
    assert options == dict(original=moves[2], rival_blend=moves[5], rival_full=moves[4])
    assert len(draws) == 2 and draws[0] == draws[1]
