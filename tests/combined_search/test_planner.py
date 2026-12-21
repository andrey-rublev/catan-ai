"""Policy-level checks for the two opt-in modes and their interaction."""
from dataclasses import asdict
from random import Random

import numpy as np
import pytest

from catan.engine import Game, Phase, actions as A
from catan.rl import endgame, forecast
from catan.rl.combined_search import BASE, PRESETS
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, SearchConfig, determinize
from catan.rl.serving import SEARCH2


def test_light_prior_changes_only_final_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Game.new(seed=8920)
    view = game.state.public_view(0)
    moves = game.legal_actions()[:2]
    monkeypatch.setattr(forecast, "opening_scores", lambda *_: np.array([1., 0.]))

    def values(weights, leaves, mask):
        # The second site leads by .006, between the two draft weights.
        assert len(leaves) == 2 * 2 * forecast.PATHS
        return None, np.repeat([.25, .256] * 2, forecast.PATHS)

    monkeypatch.setattr(forecast, "predict", values)
    for name, expected in (("combined", moves[0]), ("light", moves[1])):
        bot = SearchBot(PolicyValue(8).cpu_weights(), PRESETS[name])
        assert forecast.forecast(bot, view, moves, Random(34), {}) == expected


def test_finish_only_skips_defense_but_still_finds_win() -> None:
    s = Game.new(seed=1234).state
    s.phase, s.turn, s.setup_index, s.dice_roll = Phase.MAIN, 41, 8, 6
    for v in (21, 23, 25, 27):
        s.owners[v], s.buildings[v] = 1, 2
    s.roads[:4] = [1] * 4
    s.roads[10] = 0
    s.road_lengths[:2] = [1, 4]
    s.owners[5], s.buildings[5] = 0, 1
    s.resources[0] = [1, 1, 0, 2, 3]
    s.resources[1] = [1, 1, 0, 0, 0]
    s.bank = [19 - sum(column) for column in zip(*s.resources)]
    game = Game(s)
    view, moves = s.public_view(0), game.legal_actions()
    assert SearchBot({}, BASE).act(game, moves) == A.ROAD + 6
    assert endgame.tactic(view, moves, defend=False) is None
    for v in (30, 32, 34):
        s.owners[v], s.buildings[v] = 0, 2
    for v in (36, 38):
        s.owners[v], s.buildings[v] = 0, 1
    game = Game(s)
    bot = SearchBot({}, PRESETS["light_finish"])
    move = bot.act(game, game.legal_actions())
    assert move in (A.CITY + 5, A.CITY + 36, A.CITY + 38)
    game.step(move)
    assert game.winner == 0


@pytest.mark.parametrize("preset", PRESETS.values(), ids=PRESETS.keys())
def test_public_opening_and_settings_round_trip(preset: SearchConfig) -> None:
    assert SearchConfig(**asdict(preset)) == preset
    assert preset.balanced_opening and preset.endgame
    assert not SEARCH2["forecast"].balanced_opening and not SEARCH2["forecast"].endgame
    game = Game.new(seed=8921)
    for _ in range(14):
        game.step(game.legal_actions()[0])
    view = game.state.public_view(game.current_player)
    twin = determinize(view, Random(213))
    stream = game.state.rng.getstate()
    bot = SearchBot(PolicyValue(8).cpu_weights(), preset)
    move = bot.act(game, game.legal_actions())
    assert move in game.legal_actions()
    assert bot.act(twin, twin.legal_actions()) == move
    assert game.state.public_view(view.player) == view
    assert game.state.rng.getstate() == stream


@pytest.mark.parametrize("key", ["balanced_opening", "endgame"])
def test_unknown_mode_rejected(key: str) -> None:
    with pytest.raises(ValueError):
        SearchConfig(**{key: "off"})
