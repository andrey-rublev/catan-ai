"""The packed folder is complete, and both kinds of decision must keep the limit."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import laptop_timing as T


def test_either_kind_of_decision_can_fail_it():
    calls = lambda offers, builds: dict(today=dict(offers=[20.] * 9, builds=[20.] * 9), next=dict(offers=[offers] * 9, builds=[builds] * 9))
    assert T.verdict(calls(44., 45.))["passed"]
    assert not T.verdict(calls(46., 30.))["passed"]
    assert not T.verdict(calls(30., 46.))["passed"]


def test_the_folder_has_the_game_both_models_and_the_script(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for file in ("hard.npz", "hard.json"):
            (tmp_path / name / file).write_text(name)
    (tmp_path / "catan").mkdir()
    (tmp_path / "catan/game.py").write_text("")
    monkeypatch.setattr(T, "ROOT", tmp_path)
    monkeypatch.setattr(T, "MODELS", dict(today="a", next="b"))
    T.pack(tmp_path / "out")
    assert {p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*") if p.is_file()} == {
        "catan/game.py", "today/hard.npz", "today/hard.json", "next/hard.npz", "next/hard.json", "laptop_timing.py"}
    assert (tmp_path / "out/next/hard.npz").read_text() == "b"
