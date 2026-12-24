"""Windows can briefly deny replacing a save that a virus scanner or indexer has open."""
from pathlib import Path

import pytest

from catan.server.room import Config, Room


def test_save_survives_a_brief_denial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    room = Room(Config(seed=1729, seats=["human", "heuristic"]), "SAVE0001", 42)
    room.save(tmp_path)
    room.advance(room.game.legal_actions()[0])
    replace, denied = Path.replace, []

    def busy(self: Path, target: Path) -> Path:
        if len(denied) < 2:
            denied.append(target)
            raise PermissionError(5, "Access is denied")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    room.save(tmp_path)
    assert len(denied) == 2
    assert Room.load(tmp_path / "SAVE0001.json").history == room.history
