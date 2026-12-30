"""The strong games are split by game, a game gives a limited share, and the match shares no boards with other work."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "tools")]

import numpy as np

import board_teacher as teacher
import strong_games
import strong_values as strong
from catan.rl.encode import INPUT_SIZE


def test_no_game_is_in_two_groups():
    parts = strong.split([Path(f"{seed}.npz") for seed in range(100, 148)])
    seeds = {name: {int(p.stem) for p in paths} for name, paths in parts.items()}
    assert {s % 12 for s in seeds["held"]} == {0} and {s % 12 for s in seeds["check"]} == {1}
    assert sum(map(len, seeds.values())) == 48 and len(seeds["train"]) == 40


def test_a_long_training_game_gives_a_random_share_with_its_own_results(tmp_path):
    folder = tmp_path / "games"
    folder.mkdir()
    for seed in (12, 13, 14, 15):
        n = 60 if seed != 15 else 20
        obs = np.zeros((n, INPUT_SIZE), np.float16)
        obs[:, 0] = np.arange(n)
        np.savez(folder / f"{seed}.npz", obs=obs, won=np.arange(n) % 2 == 0)
    teacher.pack(tmp_path, strong.split(list(folder.glob("*.npz"))), 45)
    parts = {name: teacher.unpack(tmp_path, name, "cpu") for name in ("train", "held", "check")}
    assert [len(parts[n]["won"]) for n in ("train", "held", "check")] == [65, 60, 60]
    turns = parts["train"]["obs"][torch.arange(65)][:, 0].numpy()
    assert np.array_equal(turns % 2 == 0, parts["train"]["won"])
    assert len(set(turns[parts["train"]["game"] == 14])) == 45


def test_the_match_has_boards_of_its_own():
    assert strong.MATCH_FIRST > strong_games.FIRST + 1_000_000_000
