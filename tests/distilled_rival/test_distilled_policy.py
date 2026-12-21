from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from catan.engine import Game, Phase
from catan.rl.distilled_audit import BASE, OPENINGS, PRESETS
from catan.rl.distilled_fit import TEST, TRAIN, Teacher, agreement
from catan.rl.distilled_rival import DistilledBot
from catan.rl.model import PolicyValue
from catan.rl.rival_audit import _PairedBot
from catan.rl.search import SearchBot, SearchConfig


@pytest.fixture
def weights() -> dict:
    torch.manual_seed(30)
    return PolicyValue(12).cpu_weights()


def test_split_and_top_k() -> None:
    assert TRAIN.stop <= TEST.start < TEST.stop <= 9_300_000_000
    predictions = np.array([[3, 3, 1, 0]] * 4)
    assert agreement(predictions, np.eye(4)) == dict(n=4, top1=1, top3=3)


def test_teacher_reproduces_champion(weights: dict) -> None:
    teacher = Teacher(weights, BASE)
    teacher.examples = []
    champion = SearchBot(weights, BASE)
    game = Game.new(seed=111)
    while not game.state.turn:
        moves = game.legal_actions()
        action = champion.act(game, moves)
        assert teacher.act(game, moves) == action
        game.step(action)
    assert len(teacher.examples) == 8
    for features, scores in teacher.examples:
        assert len(features) == len(scores) == 10
        assert np.allclose(features.mean(axis=0), 0) and abs(scores.mean()) < 1e-10


def test_only_intervening_rivals(weights: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = DistilledBot._opening

    def record(self, view, moves, rng, prior):
        calls.append((view.player, view.setup_index))
        action = original(self, view, moves, rng, prior)
        assert action in moves
        return action

    monkeypatch.setattr(DistilledBot, "_opening", record)
    game = Game.new(seed=103)
    while game.state.setup_index < 2:
        game.step(game.legal_actions()[0])
    moves = game.legal_actions()
    rng = game.state.rng.getstate()
    before = game.state.public_view(2)
    paired = _PairedBot(weights, PRESETS[OPENINGS[0]])
    champion = SearchBot(weights, BASE)
    assert paired.act(game, moves) == champion.act(game, moves)
    assert calls == [(3, 3), (3, 4)] * 3
    assert game.state.rng.getstate() == rng and game.state.public_view(2) == before
    game.state.rng.seed(999)
    game.state.dev_deck.reverse()
    for name in OPENINGS:
        config = PRESETS[name]
        assert replace(config, balanced_opening=True) == BASE
        assert SearchConfig(**asdict(config)) == config
        bot = SearchBot(weights, config)
        assert bot.act(game, moves) == paired.options[name] in moves
    calls.clear()
    game.step(paired.options["original"])
    while game.state.turn == 0:
        moves = game.legal_actions()
        action = champion.act(game, moves)
        assert bot.act(game, moves) == action
        game.step(action)
    assert not calls


def test_unchanged_champion_never_calls_distilled(weights: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        pytest.fail("Unexpected distilled forecast")

    monkeypatch.setattr(DistilledBot, "_opening", fail)
    game = Game.new(seed=50)
    assert game.state.phase == Phase.SETUP_SETTLEMENT
    for mode in (True, "rival_blend", "rival_full"):
        bot = SearchBot(weights, replace(BASE, balanced_opening=mode))
        assert bot.act(game, game.legal_actions()) in game.legal_actions()
