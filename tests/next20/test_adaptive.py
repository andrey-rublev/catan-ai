"""Exercise the selected preset's adaptive search after the opening."""
import json
from pathlib import Path
from random import Random

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl import adaptive
from catan.rl.combined_search import PRESETS, select
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, SearchConfig, determinize


def test_frozen_search_reaches_adaptive_rollouts(python_rollouts: None, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(__file__).resolve().parents[2] / "docs" / "combined_search_frozen.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    assert select(frozen["screen"]) == frozen["selected"] == "adaptive"
    config = SearchConfig(**frozen["search"])
    assert config == PRESETS["adaptive"]
    game = Game.new(seed=8922)
    fast = HeuristicBot()
    while game.state.phase != Phase.MAIN or len(game.legal_actions()) < 2:
        game.step(fast.act(game, game.legal_actions()))
    view = game.state.public_view(game.current_player)
    twin = determinize(view, Random(204))
    sampled = []

    def record(snapshot, rng):
        sampled.append(snapshot)
        return determinize(snapshot, rng)

    monkeypatch.setattr(adaptive, "determinize", record)
    bot = SearchBot(PolicyValue(8).cpu_weights(), config)
    move = bot.act(game, game.legal_actions())
    assert move in game.legal_actions()
    count = len(sampled)
    assert count in (3, 10)
    assert bot.act(twin, twin.legal_actions()) == move
    assert sampled == [view] * (2 * count)
