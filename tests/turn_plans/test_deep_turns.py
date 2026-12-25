"""The deeper level differs from the Hard AI only in how long it compares whole turns."""
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

if not (ROOT / "checkpoints" / "v11a-turns" / "hard.npz").exists():
    pytest.skip("needs v11a-turns", allow_module_level=True)

import deep_turns as deep
from catan.engine import Game
from catan.rl.portable import PortableModel
from catan.rl.trading import room_moves


def test_budgets_change_only_the_plan_settings():
    fast = asdict(deep.trader("fast").planner.config)
    assert fast == asdict(PortableModel(deep.CHAMPION).search)
    for name, budget in deep.BUDGETS.items():
        config = asdict(deep.trader(name).planner.config)
        assert {k for k in config if config[k] != fast[k]} == set(budget)
    assert not hasattr(deep.plain().config, "turns")


def test_opening_is_unchanged():
    game, fast, huge = Game.new(4, seed=2_569_000_000_002, player_trades=True), deep.trader("fast"), deep.trader("huge")
    while not game.state.turn:
        moves = room_moves(game)
        move = moves[0] if len(moves) == 1 else fast.act(game, moves)
        assert len(moves) == 1 or huge.act(game, moves) == move
        game.step(move)
