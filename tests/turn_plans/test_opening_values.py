from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from deep_turns import CHAMPION

if not CHAMPION.exists():
    pytest.skip("Needs v11a-turns", allow_module_level=True)

from catan.rl import forecast
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader, _prepare
from catan.rl.search import JudgedOpeningSearch, OpeningSearch, SearchBot, load_config
from catan.rl.trading import room_moves
import opening_values as probe

SEED = 2_589_100_000_000


def test_without_other_values_the_opening_is_todays():
    planner = probe.trader("fast").planner
    same = SearchBot(planner.main_policy, planner.config)
    _, usual, _ = probe.draft(SEED)
    for seat in range(4):
        assert probe.draft(SEED, seat, same)[1] == usual


@pytest.mark.parametrize("arm", probe.ARMS)
def test_only_the_end_of_a_forecast_asks_the_second_network(arm, monkeypatch):
    planner, bot, asked = probe.trader("fast").planner, probe.opener(arm), []
    assert bot.weights is planner.main_policy and bot.forecast_values is planner.weights
    assert any(not np.array_equal(bot.weights[k], bot.forecast_values[k]) for k in bot.weights)
    predict = forecast.predict

    def spy(weights, x, mask):
        asked.append(weights is planner.weights)
        return predict(weights, x, mask)

    monkeypatch.setattr(forecast, "predict", spy)
    probe.trader("fast").cache.clear()
    game, _, _ = probe.draft(SEED)
    assert asked and not any(asked)  # v11a-turns itself still asks its first network
    asked.clear()
    probe.draft(SEED, 3, bot)  # the last seat picks twice in a row
    assert any(asked)
    assert game.state.turn


def test_the_gate_plays_the_screened_opening_and_changes_nothing_else(tmp_path):
    opening = json.loads(probe.ARMS["deep"].read_text())
    source = CHAMPION.with_name("best.pt")
    player = _prepare(source, tmp_path / "candidate.pt", opening=opening, judged=True)
    config = player.search
    assert type(config) is JudgedOpeningSearch and load_config(asdict(config)) == config
    assert "judged" not in asdict(probe.opener("deep").config)
    assert type(load_config(asdict(probe.opener("deep").config))) is OpeningSearch
    with pytest.raises(ValueError, match="--judged"):
        _prepare(source, tmp_path / "bad.pt", judged=True)

    served, hard = _CachedTrader(Player(player.weights, None)), probe.trader("fast")
    for seat in (0, 3):
        assert probe.draft(SEED, seat, served)[1] == probe.draft(SEED, seat, probe.opener("deep"))[1]
    game, compared = probe.draft(SEED)[0], 0
    while not game.is_over and compared < 60:
        moves = room_moves(game)
        move = moves[0]
        if len(moves) > 1:
            move, compared = hard.act(game, moves), compared + 1
            assert served.act(game, moves) == move
        game.step(move)
    assert compared == 60
