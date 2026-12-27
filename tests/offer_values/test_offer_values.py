"""What the rl_v13 run collects, and that its match plays the bot the release gate would build."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import offer_values as tool
from catan.engine import Game
from catan.rl import native, release_gate as release
from catan.rl.portable import PortableModel
from catan.rl.trading import room_moves

SEED = 2_823_000_000_000
pytestmark = pytest.mark.skipif(native._LIB is None or not tool.HARD.exists(), reason="needs native Hard")


def test_a_block_can_be_repeated_and_is_read_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "BLOCK", 1)
    monkeypatch.setattr(tool, "GAMES", SEED)
    folder = tmp_path / "games"
    folder.mkdir()
    tool.collect(0, folder)
    first = tool.load(folder, lambda b: True)
    assert first["obs"].shape == (tool.OWN + tool.OTHERS, tool.INPUT_SIZE)
    assert first["mine"].sum() == tool.OWN and set(first["game"]) == {SEED}
    tool.player.cache_clear()
    tool.collect(0, folder)
    again = tool.load(folder, lambda b: True)
    assert all(np.array_equal(first[k], again[k]) for k in first)


def test_the_match_plays_the_bot_of_the_gate(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)  # Any other network shows what is wired where.
    old = PortableModel(tool.HARD).networks()[1]
    values = tmp_path / "value.npz"
    np.savez(values, **{k: v + rng.normal(0, .01, v.shape).astype(v.dtype) for k, v in old.items()})
    made = release._prepare(tool.HARD.with_name("best.pt"), tmp_path / "best.pt", values=release._values(values))
    gate, ours, today = release._CachedTrader(made), tool.candidate(values), tool.player(9)
    game, same, other = Game.new(4, seed=SEED, player_trades=True), 0, 0
    while not game.is_over and same < 150:
        moves = room_moves(game)
        if len(moves) == 1:
            game.step(moves[0])
            continue
        move = ours.act(game, moves)
        assert move == gate.act(game, moves)
        other += move != today.act(game, moves)
        same += 1
        game.step(move)
    assert other
