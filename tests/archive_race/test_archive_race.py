import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from catan.server.history import Replay, Step, archives, routes

CODE = "ABCDEF01"
URL = f"/api/history/{CODE}"


@pytest.fixture
def replay(tmp_path: Path) -> Replay:
    step = Step(turn=1, current_player=0, phase="OVER", owners=[-1]*54,
                buildings=[0]*54, roads=[-1]*72, robber=0, visible_vp=[10, 4],
                dice_roll=6, event="")
    game = Replay(date="2026-12-23", seed=5, separate_red=True, player_trades=False,
                  seats=["raider", "road"], colors=list(range(4)), scores=[10, 4],
                  winner=0, steps=[step, step])
    game.save(tmp_path, CODE)
    return game


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(routes(tmp_path, {}))
    with TestClient(app) as session:
        yield session


def test_archive_race(tmp_path: Path, replay: Replay, client: TestClient) -> None:
    start = Barrier(4)

    def save() -> int:
        start.wait()
        failures = 0
        for _ in range(500):
            try:
                replay.save(tmp_path, CODE)
            except PermissionError:
                failures += 1
        return failures

    def scan() -> int:
        start.wait()
        return sum(not list(archives(tmp_path)) for _ in range(500))

    def fetch(url: str) -> int:
        start.wait()
        failures = 0
        for _ in range(100):
            try:
                response = client.get(url)
            except PermissionError:
                failures += 1
                continue
            failures += response.status_code != 200 or response.json()["scores"] != replay.scores
        return failures

    with ThreadPoolExecutor(4) as pool:
        jobs = dict(save=pool.submit(save), scan=pool.submit(scan),
                    read=pool.submit(fetch, URL), export=pool.submit(fetch, URL + "/export"))
        counts = {name: job.result() for name, job in jobs.items()}
    assert not any(counts.values()), counts


def test_archive_retries(tmp_path: Path, replay: Replay, client: TestClient) -> None:
    path = tmp_path / f"{CODE}.json"
    replace = path.with_suffix(".tmp").replace
    with patch.object(Path, "replace", side_effect=[PermissionError(), None]) as attempt:
        replay.save(tmp_path, CODE)
        assert attempt.call_count == 2
    replace(path)

    raw = path.read_bytes()
    attempts = 0

    def busy_read() -> bytes:
        nonlocal attempts
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        attempts += 1
        if attempts == 1:
            raise PermissionError
        return raw

    with patch.object(Path, "read_bytes", side_effect=busy_read):
        response = client.get(URL + "/export")
    assert attempts == 2
    assert response.content == raw
    assert f"Tidehold-{CODE}.json" in response.headers["content-disposition"]


@pytest.mark.parametrize("failure", [b"{", PermissionError()])
def test_unreadable_archive(tmp_path: Path, replay: Replay, client: TestClient,
                            failure: bytes | PermissionError) -> None:
    with patch.object(Path, "read_bytes", return_value=failure,
                      side_effect=None if isinstance(failure, bytes) else failure):
        assert client.get(URL).status_code == 422
        assert client.get(URL + "/export").status_code == 422
        assert not list(archives(tmp_path))
