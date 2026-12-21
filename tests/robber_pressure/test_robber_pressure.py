from dataclasses import asdict, replace

import pytest

from catan.engine import Game, Phase, actions as A
from catan.rl.pressure_audit import BASE, PRESETS
from catan.rl.robber_pressure import redirect
from catan.rl.search import SearchBot, SearchConfig


def theft(tile: int, player: int) -> int:
    return A.encode(A.Action(A.K.MOVE_ROBBER, tile, player))


def position() -> Game:
    state = Game.new(seed=12, beginner=True).state
    state.phase = Phase.ROBBER
    state.turn = 21
    # Opposite corners and an isolated site on the far coast.
    for tile, owner, level in [(0, 1, 1), (18, 1, 2), (2, 2, 2), (16, 2, 2)]:
        v = next(v for v in state.board.tile_vertices[tile] if len(state.board.vertex_tiles[v]) == 1)
        state.owners[v], state.buildings[v] = owner, level
    for p in (1, 2):
        state.resources[p][0] = 1
        state.bank[0] -= 1
    return Game(state)


def test_tile_keeps_victim_and_excludes_self_blocks() -> None:
    game = position()
    s = game.state
    moves = game.legal_actions()
    a, b = theft(0, 1), theft(18, 1)
    assert a in moves and b in moves
    v = s.public_view(0)
    assert redirect(v, moves, a, "tile") == b
    assert redirect(v, moves, b, "tile_unblock") == b
    assert redirect(v, moves, a, "unblock") == a
    assert redirect(v, moves, a, "pressure") == theft(2, 2)  # same pips on 2 and 16
    assert redirect(v, moves, theft(16, 2), "tile") == theft(16, 2)
    assert redirect(v, [a], a, "pressure") == a
    other = next(x for x in s.board.tile_vertices[18] if s.owners[x] == -1)
    s.owners[other], s.buildings[other] = 0, 1
    assert redirect(s.public_view(0), moves, a, "tile") == a


def test_victim_uses_visible_points_only_and_preserves_ties() -> None:
    game = position()
    a, b = theft(0, 1), theft(2, 2)
    view = game.state.public_view(0)
    assert redirect(view, [a, b], a, "victim") == b
    assert redirect(replace(view, visible_vp=(2, 4, 4, 2)), [a, b], a, "victim") == a
    game.state.dev_cards[1][4] = 2
    before = game.state.rng.getstate()
    bot = SearchBot({}, PRESETS["victim"])
    assert bot.act(game, [a, b]) == b
    assert game.state.rng.getstate() == before


def test_preserve_tactics(monkeypatch: pytest.MonkeyPatch) -> None:
    game = position()
    moves = game.legal_actions()
    monkeypatch.setattr("catan.rl.endgame.tactic", lambda *args, **kwargs: theft(0, 1))
    assert SearchBot({}, PRESETS["pressure"]).act(game, moves) == theft(0, 1)


def test_unblock_only_replaces_legal_blocked_roll() -> None:
    view = replace(position().state.public_view(1), phase=Phase.PRE_ROLL, current_player=1)
    moves = [A.ROLL, A.KNIGHT, A.ROAD_BUILDING]
    assert redirect(view, moves, A.ROLL, "pressure") == A.ROLL
    view = replace(view, robber=0)
    assert redirect(view, moves, A.ROLL, "unblock") == A.KNIGHT
    assert redirect(view, moves, A.ROLL, "tile") == A.ROLL
    assert redirect(view, moves, A.ROAD_BUILDING, "pressure") == A.ROAD_BUILDING
    assert redirect(view, [A.ROLL], A.ROLL, "pressure") == A.ROLL


def test_opt_in_modes_preserve_serialization() -> None:
    assert BASE.endgame is True
    for name, preset in PRESETS.items():
        assert SearchConfig(**asdict(preset)) == replace(BASE, endgame=name)
        assert preset.rollout_steps == 0
    with pytest.raises(ValueError):
        SearchConfig(endgame="pressure")
    with pytest.raises(ValueError):
        replace(BASE, endgame="typo")
