"""Public decisions, fixed work budgets, and pre-change policy traces."""
from dataclasses import replace
from hashlib import sha256
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl import adaptive
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, SearchConfig, determinize
from catan.rl.serving import SEARCH2


@pytest.fixture(scope="module")
def weights() -> dict[str, np.ndarray]:
    return {k: np.zeros_like(v) for k, v in PolicyValue(8).cpu_weights().items()}


@pytest.mark.parametrize("kwargs,digest", [
    ({}, "b1bdb335ce154b460d5a7229b98d609f282d859e3637f276b8deef204bb2992a"),
    (dict(draft=True, samples=5), "c7f61c3f043e5b5fe4fcc474f444872bcdfe5607d0c83baccb08fd17ef0786de"),
    (dict(worlds=4), "6b36ac94d6f65115f337a0790f70313b86f6ee17157ae2493067d75138e4b8a7"),
    (dict(draft=True, routes=True), "41e01ea555d2d598848f4253d7b9ad32af350106510cac543bc5828057e438c2"),
])
def test_old_presets(weights: dict, kwargs: dict, digest: str) -> None:
    # Digests from the original planner with all network parameters zero.
    game = Game.new(seed=7_010_000_000, max_turns=48)
    bot = SearchBot(weights, SearchConfig(**kwargs))
    trace = []
    while not game.is_over:
        move = bot.act(game, game.legal_actions())
        trace.append(move)
        game.step(move)
    assert sha256(str(trace).encode()).hexdigest() == digest


@pytest.mark.parametrize("preset", SEARCH2.values(), ids=SEARCH2.keys())
def test_public_replay(weights: dict, preset: SearchConfig) -> None:
    # Exercise the value head too. Identical constant predictions could mask
    # leakage from simulated opponents' decisions into the final ranking.
    generator = np.random.default_rng(1)
    weights = {key: generator.normal(0, .1, v.shape).astype(np.float32)
               for key, v in weights.items()}
    game = Game.new(seed=7_010_000_001, max_turns=72)
    a, b = (SearchBot(weights, preset, seed=34) for _ in range(2))
    rng = Random(98)
    changed = set()
    while not game.is_over:
        legal = game.legal_actions()
        state = game.state
        view = state.public_view(game.current_player)
        stream = state.rng.getstate()
        move = a.act(game, legal)
        assert move in legal
        assert state.public_view(game.current_player) == view
        assert stream == state.rng.getstate()
        if len(legal) > 1:
            twin = determinize(view, rng)
            assert twin.state.public_view(view.player) == view
            assert twin.state.rng.getstate() != stream
            for key in ("resources", "dev_cards", "dev_deck"):
                if getattr(state, key) != getattr(twin.state, key):
                    changed.add(key)
            assert b.act(twin, twin.legal_actions()) == move
        game.step(move)
    assert changed == {"resources", "dev_cards", "dev_deck"}


def test_forecast_pairs_rolls_and_returns_to_root(weights: dict,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    bot = SearchBot(weights, replace(SEARCH2["forecast"], samples=2))
    game = Game.new(seed=7_010_000_003)
    for _ in range(4):
        game.step(game.legal_actions()[0])
    assert game.current_player == 2
    paths = []
    advance = bot._advance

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
        assert (sim.current_player, sim.state.phase) == (2, Phase.MAIN)
        assert sim.state.turn == len(rolls) == 15
        paths.append((deck, rolls))

    monkeypatch.setattr(bot, "_advance", record)
    legal = game.legal_actions()
    assert bot.act(game, legal) in legal
    assert len(paths) == 2 * 7 * 2
    assert paths[0] != paths[1]
    for start in (0, 14):
        assert paths[start:start + 14] == paths[start:start + 2] * 7


@pytest.mark.parametrize("gap,expected", [(1., 3), (0., 10)])
def test_adaptive_work(python_rollouts: None, weights: dict, monkeypatch: pytest.MonkeyPatch,
                       gap: float, expected: int) -> None:
    game = Game.new(seed=7_010_000_002)
    fast = HeuristicBot()
    while game.state.phase != Phase.MAIN or len(game.legal_actions()) < 2:
        game.step(fast.act(game, game.legal_actions()))
    worlds = []

    def counted(view, rng):
        worlds.append(view)
        return determinize(view, rng)

    monkeypatch.setattr(adaptive, "determinize", counted)
    view = game.state.public_view(game.current_player)
    moves = game.legal_actions()[:2]
    result = adaptive.race(SearchBot(weights, SEARCH2["adaptive"]), view, moves,
                           np.array([gap, 0.]), Random(7))
    assert result == moves[0]
    assert worlds == [view] * expected
