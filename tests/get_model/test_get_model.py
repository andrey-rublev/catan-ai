from hashlib import sha256
from pathlib import Path

import pytest

from catan import get_model
from catan.rl.trader_install_config import HARD_ORDER


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    folder = tmp_path / "release"
    folder.mkdir()
    for name in get_model.FILES:
        (folder / name).write_bytes(name.encode())
    monkeypatch.setattr(get_model, "FILES", {n: sha256(n.encode()).hexdigest() for n in get_model.FILES})
    return folder.as_uri() + "/"


def test_gets_what_is_missing_or_damaged(tmp_path: Path, source: str) -> None:
    assert get_model.fetch(tmp_path / "a", source) == ["hard.json", "hard.npz"]
    assert get_model.fetch(tmp_path / "a", source) == []
    (tmp_path / "a/hard.npz").write_bytes(b"half")
    assert get_model.fetch(tmp_path / "a", source) == ["hard.npz"]


def test_refuses_another_file(tmp_path: Path, source: str) -> None:
    (tmp_path / "release/hard.json").write_bytes(b"other")
    with pytest.raises(RuntimeError):
        get_model.fetch(tmp_path / "a", source)
    assert not list((tmp_path / "a").iterdir())


def test_it_is_the_model_the_app_plays_first() -> None:
    assert get_model.NAME == HARD_ORDER[0]
