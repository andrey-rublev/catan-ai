"""Positions survive the packing, a stopped fit goes on as if nothing happened, and teachers are averaged as written."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "tools")]

torch.set_num_threads(1)  # Small networks: more threads only wait for each other.

import numpy as np

import board_teacher as teacher
import board_values as board
import hard_values as hard
import value_lesson as lesson
from catan.rl.encode import INPUT_SIZE


def games(folder: Path, seeds, n: int = 9) -> dict[int, np.ndarray]:
    folder.mkdir(parents=True)
    made = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        made[seed] = rng.choice(np.array([0, 1, .2, 1 / 3, 2.6], np.float16), (n, INPUT_SIZE))
        np.savez(folder / f"{seed}.npz", obs=made[seed], won=rng.integers(0, 2, n), value=np.zeros(n))
    return made


def test_packed_positions_are_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(hard, "OUT", tmp_path / "data")
    made = games(tmp_path / "data" / "games", range(1, 26))
    judged = games(tmp_path / "data" / "check", (100, 101))
    teacher.pack(tmp_path, teacher.split(0))
    parts = {name: teacher.unpack(tmp_path, name, "cpu") for name in ("train", "held", "check")}
    assert set(parts["held"]["game"]) == {12, 24} and set(parts["check"]["game"]) == {100, 101}
    assert not set(parts["train"]["game"]) & {12, 24}
    for part in parts.values():
        for seed in set(part["game"]):
            rows = torch.from_numpy(np.flatnonzero(part["game"] == seed))
            assert np.array_equal(part["obs"][rows].numpy(), {**made, **judged}[seed].astype(np.float32))


def test_a_rare_number_becomes_the_nearest(tmp_path):
    common = np.repeat(np.arange(256, dtype=np.float16), 3)
    np.savez(tmp_path / "1.npz", obs=np.append(common, np.float16(7.25)))
    book, nearest = teacher.codebook([tmp_path / "1.npz"])
    assert len(book) == 256 and book[nearest[np.array([7.25], np.float16).view(np.uint16)]] == 7


def test_a_stopped_fit_ends_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "BATCH", 16), monkeypatch.setattr(teacher, "SAVE_S", -1)
    rng = np.random.default_rng(0)
    obs = teacher.Positions(torch.from_numpy(rng.integers(0, 2, (64, INPUT_SIZE), np.uint8)), torch.tensor([0., 1.]), "cpu")
    target, held = torch.from_numpy(rng.random(64, np.float32)), dict(obs=obs, won=rng.integers(0, 2, 64))

    def fit(folder):
        folder.mkdir(exist_ok=True)
        torch.manual_seed(1)
        return teacher.fit("net", board.BoardNet(8, 1), obs, target, held, 2, 5, folder, "cycle")

    whole = fit(tmp_path / "whole")
    saves, replace = [], teacher.os.replace

    def stop(*names):
        replace(*names)
        saves.append(1)
        if len(saves) == 5:
            raise KeyboardInterrupt
    monkeypatch.setattr(teacher.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        fit(tmp_path / "stopped")
    again = fit(tmp_path / "stopped")
    assert len(saves) == 8  # Eight steps in all, none twice.
    assert all(torch.equal(a, b) for a, b in zip(whole.state_dict().values(), again.state_dict().values()))


def test_teachers_are_averaged_in_log_odds():
    parts = dict(flat=np.array([2.]), a=np.array([1.]), b=np.array([3.]))
    assert teacher.average(parts, ["a", "b"], False) == 2 and teacher.average(parts, ["a"], True) == 1.5


@pytest.mark.skipif(not board.FLAT.exists(), reason="Needs the networks in runs/")
def test_flat_answers_like_the_app():
    obs = np.random.default_rng(0).integers(0, 2, (6, INPUT_SIZE)).astype(np.float16)
    with torch.no_grad():
        got = teacher.Flat(board.network(board.FLAT))(torch.from_numpy(obs).float()).numpy()
    assert np.allclose(teacher.chance(got), lesson.flat(obs), atol=1e-5)
