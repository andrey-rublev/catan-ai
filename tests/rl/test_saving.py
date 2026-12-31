import os

import pytest

from catan.rl import train


def test_saving_waits_while_windows_blocks_the_file(tmp_path, monkeypatch):
    path, tries, replace = tmp_path / "clock.json", [], os.replace

    def blocked(a, b):
        tries.append(a)
        if len(tries) < 4:
            raise PermissionError(5, "Access is denied")
        replace(a, b)

    monkeypatch.setattr(train, "sleep", lambda _: None)
    monkeypatch.setattr(train.os, "replace", blocked)
    train.save_json({"hours": 1.5}, path)
    assert len(tries) == 4 and "1.5" in path.read_text()


def test_saving_gives_up_on_a_file_that_stays_blocked(tmp_path, monkeypatch):
    def blocked(a, b):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(train, "sleep", lambda _: None)
    monkeypatch.setattr(train.os, "replace", blocked)
    with pytest.raises(PermissionError):
        train.save_json({"hours": 1.5}, tmp_path / "clock.json")
