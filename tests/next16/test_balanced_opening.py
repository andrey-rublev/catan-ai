"""Task 16 checks for stratification, paired simulations and opt-in behavior."""
from collections import Counter
from random import Random

import numpy as np
import pytest

from catan.engine import Game, Phase
from catan.rl.balanced_opening import PRESET
from catan.rl.forecast import _paths, _widen
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, determinize
from catan.rl.serving import SEARCH2


def test_coverage() -> None:
    paths = _paths(Random(73), 16)
    assert len(paths) == 12
    assert paths == _paths(Random(73), 16)
    assert paths != _paths(Random(74), 16)
    for turn in range(0, 15, 3):
        assert sorted(i for path in paths for i in path[turn:turn + 3]) == list(range(36))
    # Even the last partial block gets one outcome per three-element stratum.
    order = sorted(range(36), key=lambda i: i // 6 + i % 6)
    for turn in range(16):
        assert sorted(order.index(path[turn]) // 3 for path in paths) == list(range(12))


@pytest.mark.parametrize("size", [4, 8, 54])
def test_extra_sites(size: int) -> None:
    game = Game.new(seed=123)
    view = game.state.public_view(0)
    moves = game.legal_actions()[:size]
    original = np.arange(min(size, 7))[::-1]
    widened = _widen(view, moves, original)
    assert widened[:len(original)].tolist() == original.tolist()
    assert len(set(widened)) == len(widened) == min(size, 10)
    assert all(0 <= i < size for i in widened)


def test_paired_paths(python_rollouts: None, monkeypatch: pytest.MonkeyPatch) -> None:
    game = Game.new(seed=216)
    for _ in range(4):
        game.step(game.legal_actions()[0])
    assert game.current_player == 2
    bot = SearchBot(PolicyValue(8).cpu_weights(), PRESET)
    advance = bot._advance
    records = []

    def record(sim: Game, p: int, end: int, dice: Random) -> None:
        deck = tuple(sim.state.dev_deck)
        rolls = []
        step = sim.step

        def track(move: int) -> None:
            step(move)
            if move == 0:
                rolls.append(sim.state.dice_roll)

        sim.step = track
        advance(sim, p, end, dice)
        assert (sim.current_player, sim.state.phase, len(rolls)) == (2, Phase.MAIN, 15)
        records.append((deck, rolls))

    monkeypatch.setattr(bot, "_advance", record)
    legal = game.legal_actions()
    assert bot.act(game, legal) in legal
    assert len(records) == 240
    expected = Counter(a + b for a in range(1, 7) for b in range(1, 7))
    for start in (0, 120):
        first = records[start:start + 12]
        assert records[start:start + 120] == first * 10
        for t in range(0, 15, 3):
            assert Counter(x for _, rolls in first for x in rolls[t:t + 3]) == expected


def test_snapshot_and_play_after_setup() -> None:
    game = Game.new(seed=321, max_turns=20)
    weights = PolicyValue(8).cpu_weights()
    bot = SearchBot(weights, PRESET)
    champion = SearchBot(weights, SEARCH2["forecast"])
    assert not champion.config.balanced_opening
    for _ in range(14):
        game.step(game.legal_actions()[0])
    view = game.state.public_view(game.current_player)
    twin = determinize(view, Random(235))
    assert twin.state.dev_deck != game.state.dev_deck
    stream = game.state.rng.getstate()
    move = bot.act(game, game.legal_actions())
    assert move == bot.act(twin, twin.legal_actions())
    assert game.state.rng.getstate() == stream
    assert game.state.public_view(view.player) == view
    game.step(move)
    while not game.is_over:
        moves = game.legal_actions()
        chosen = champion.act(game, moves)
        assert bot.act(game, moves) == chosen
        game.step(chosen)
