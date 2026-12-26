from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from deep_turns import CHAMPION

if not CHAMPION.exists():
    pytest.skip("Needs v11a-turns", allow_module_level=True)

from catan.rl import forecast
from catan.rl.search import SearchBot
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
