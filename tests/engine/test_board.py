from collections import Counter
from random import Random

import numpy as np
import pytest

from catan.engine import (
    ACTION_SPACE_SIZE, Action, ActionType, Board, DESERT, Game, Phase, decode, encode,
)
from catan.engine.render import ascii


def test_topology():
    b = Board.generate(4)
    assert (len(b.tile_xy), len(b.vertex_xy), len(b.edge_vertices)) == (19, 54, 72)
    assert len(set(b.edge_vertices)) == 72
    assert len({v for e in b.harbor_edges for v in b.edge_vertices[e]}) == 18
    for e, (u, v) in enumerate(b.edge_vertices):
        assert u < v and v in b.vertex_neighbors[u] and u in b.vertex_neighbors[v]
        assert e in b.vertex_edges[u] and e in b.vertex_edges[v]
        assert set(b.edge_neighbors[e]) == (set(b.vertex_edges[u] + b.vertex_edges[v]) - {e})
        if e in b.harbor_edges:
            assert len(set(b.vertex_tiles[u]) & set(b.vertex_tiles[v])) == 1
            assert b.vertex_harbor[u] == b.vertex_harbor[v] == b.harbors[b.harbor_edges.index(e)]
    for t, vertices in enumerate(b.tile_vertices):
        assert len(set(vertices)) == 6
        for u, v in zip(vertices, vertices[1:] + vertices[:1]):
            assert v in b.vertex_neighbors[u] and t in b.vertex_tiles[v]
        for n in b.tile_neighbors[t]:
            assert len(set(vertices) & set(b.tile_vertices[n])) == 2


def test_board_generation():
    fixed = Board.generate(0, beginner=True)
    assert fixed == Board.generate(42, beginner=True)
    assert fixed.numbers[9] == 0
    assert len({Board.generate(i) for i in range(10)}) == 10
    for seed in range(100):
        b = Board.generate(seed)
        assert b == Game.new(seed=seed).state.board
        assert Counter(b.resources) == {DESERT: 1, 0: 4, 1: 3, 2: 4, 3: 4, 4: 3}
        assert sorted(b.harbors) == [0, 1, 2, 3, 4, 5, 5, 5, 5]
        assert b.numbers[b.resources.index(DESERT)] == 0
        assert sorted(b.numbers) == [0, 2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        assert not adjacent_red(b)
    assert any(adjacent_red(Board.generate(i, separate_red=False)) for i in range(20))


def adjacent_red(board):
    return any(board.numbers[t] in (6, 8) and board.numbers[n] in (6, 8)
               for t in range(19) for n in board.tile_neighbors[t])


def test_codec_and_invalid_moves():
    for i in range(ACTION_SPACE_SIZE):
        assert encode(decode(i)) == i
    for i in (-1, ACTION_SPACE_SIZE):
        with pytest.raises(ValueError):
            decode(i)
    with pytest.raises(ValueError):
        encode(Action(ActionType.BUILD_CITY, 160))
    for n in (1, 5):
        with pytest.raises(ValueError):
            Game.new(n)
    game = Game.new(4, 0)
    initial = game.state.public_view(0)
    game.legal_actions().clear()
    with pytest.raises(ValueError):
        game.step(0)
    assert initial == game.state.public_view(0)
    assert len(game.legal_actions()) == 54


@pytest.mark.parametrize("players", (2, 3, 4))
def test_setup(players):
    game = Game.new(players, 11)
    s = game.state
    blocked = set()
    for i, p in enumerate([*range(players), *reversed(range(players))]):
        assert s.current_player == s.turn_player == p
        assert s.phase == Phase.SETUP_SETTLEMENT
        assert {decode(m).a for m in game.legal_actions()} == set(range(54)) - blocked
        move = game.legal_actions()[-1]
        v = decode(move).a
        blocked.update((v, *s.board.vertex_neighbors[v]))
        game.step(move)
        assert s.buildings[v] == 1 and s.owners[v] == p
        assert s.phase == Phase.SETUP_ROAD
        assert {decode(m).a for m in game.legal_actions()} == set(s.board.vertex_edges[v])
        expected = [0] * 5
        if i >= players:
            for t in s.board.vertex_tiles[v]:
                r = s.board.resources[t]
                if r != DESERT:
                    expected[r] += 1
        assert s.resources[p] == expected
        game.step(game.legal_actions()[0])
    assert s.phase == Phase.PRE_ROLL and s.turn == 1 and s.current_player == 0
    assert all(s.roads.count(p) == 2 for p in range(players))
    assert ascii(s) == ascii(s.public_view(1))


def test_determinism_masks_and_clone():
    game = Game.new(3, 98)
    rng = Random(847)
    for _ in range(40):
        game.step(rng.choice(game.legal_actions()))
    clone = game.clone()
    assert clone.state.board is game.state.board
    assert clone.state.rng is not game.state.rng
    for _ in range(300):
        moves = game.legal_actions()
        assert moves == clone.legal_actions()
        mask = game.legal_mask()
        assert mask.shape == (ACTION_SPACE_SIZE,) and mask.dtype == np.bool_
        assert sorted(moves) == np.flatnonzero(mask).tolist()
        if not moves:
            break
        i = rng.choice(moves)
        before = clone.state.public_view(0)
        game.step(np.int64(i))
        assert clone.state.public_view(0) == before
        clone.step(i)
        for p in range(3):
            assert game.state.public_view(p) == clone.state.public_view(p)
        assert game.state.dev_deck == clone.state.dev_deck
        assert game.state.rng.getstate() == clone.state.rng.getstate()
