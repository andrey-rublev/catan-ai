"""Training on differences must keep the board, the pairing and the statistics honest."""
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import value_gaps as gaps
from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.engine.board import EDGE_VERTICES, HARBOR_EDGES, TILE_VERTICES, VERTEX_EDGES
from catan.rl.encode import EDGES, INPUT_SIZE, TILES, VERTICES, encode
from catan.rl.search import SearchBot


def midgame(seed: int = 3):
    game, bot = Game.new(4, seed=seed), HeuristicBot()
    while game.state.turn < 30 or game.state.phase != Phase.MAIN or sum(game.state.resources[game.current_player]) < 4:
        game.step(bot.act(game, game.legal_actions()))
    return game.state.public_view(game.current_player)


def test_symmetries_keep_the_board_together():
    x, columns = encode(midgame()).flat(), gaps.symmetries()
    assert len({tuple(c) for c in columns}) == len(columns) == 6
    assert sum((c == np.arange(INPUT_SIZE)).all() for c in columns) == 1
    corners = TILES[0] * TILES[1]
    sides = corners + VERTICES[0] * VERTICES[1]
    for c in columns:
        assert sorted(c) == list(range(INPUT_SIZE))
        y = x[c]
        tiles, vertices, edges = (y[:corners].reshape(TILES), y[corners:sides].reshape(VERTICES),
                                  y[sides:sides + EDGES[0] * EDGES[1]].reshape(EDGES))
        income = np.zeros((54, 5))
        for tile, corner in zip(tiles, TILE_VERTICES):
            income[list(corner)] += tile[:5] * tile[7]
        np.testing.assert_allclose(vertices[:, 16:], income, atol=1e-6)
        harbours = {v for e in HARBOR_EDGES for v in EDGE_VERTICES[e]}
        assert set(np.flatnonzero(vertices[:, 8:14].any(1))) == harbours
        for v, owner in zip(*np.nonzero(vertices[:, :4] + vertices[:, 4:8])):
            assert edges[list(VERTEX_EDGES[v]), owner].any()  # Every town still touches a road of its owner.
        np.testing.assert_array_equal(y[sides + EDGES[0] * EDGES[1]:], x[sides + EDGES[0] * EDGES[1]:])


def test_equal_turns_share_every_playout(monkeypatch):
    monkeypatch.setattr(gaps, "PLAYOUTS", 6)
    view = midgame()
    reached, wins = gaps.playouts(SearchBot({}), view, [(), ()], Random(1))
    assert len(reached) == 2 and wins[0] == wins[1]


def test_playout_noise_is_removed():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(8000), 5)
    truth = np.clip(.3 + .05 * rng.standard_normal(40000), 0, 1)
    halves = rng.binomial(12, truth, (2, 40000)) / 12
    old = np.full(40000, .3)
    data = dict(halves=halves, group=group, game=group // 100, value=old)
    assert gaps.explained(data, truth) == pytest.approx(1, abs=.1)
    assert gaps.explained(data, old) == 0
    assert gaps.compare(data, truth, old)["ci95"][0] > .5
