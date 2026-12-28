"""Unfinished games outlive the app, and only somebody with a seat sees them."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright
import pytest
import uvicorn

from catan.server.app import DIST, create_app

SEATS = ["human", "random", "random", "random"]


def app(tmp_path: Path):
    return create_app(tmp_path / "saves", games=tmp_path / "games")


def start(client: TestClient, moves: int = 2, **more) -> tuple[str, str]:
    """A new game with some moves of its human. The first two place a settlement and a road."""
    game = client.post("/api/games", json=dict(dict(seats=SEATS, seed=1729, delay_ms=0), **more)).json()
    code, token = game["id"], next(iter(game["tokens"]))
    if moves:
        with client.websocket_connect(f"/api/games/{code}") as ws:
            ws.send_json(dict(token=token))
            frame = ws.receive_json()
            while moves:
                if frame["current_player"] == frame["player"]:
                    ws.send_json(dict(action=frame["actions"][0]["id"], rev=frame["rev"]))
                    moves -= 1
                frame = ws.receive_json()
    return code, token


def unfinished(client: TestClient, games: dict[str, str]) -> list[dict]:
    response = client.post("/api/games/unfinished", json=dict(games=games))
    assert response.status_code == 200
    return response.json()


def test_a_game_goes_on_after_a_restart(tmp_path: Path) -> None:
    with TestClient(app(tmp_path)) as client:
        code, token = start(client)
        untouched, other = start(client, 0)
    saved = json.loads((tmp_path / "saves" / f"{code}.json").read_text(encoding="utf-8"))
    server = app(tmp_path)
    with TestClient(server) as client:
        [game] = unfinished(client, {code: token, untouched: other})
        assert (game["id"], game["seat"], game["seats"]) == (code, 0, SEATS)
        assert game["moves"] == len(saved["moves"]) >= 2 and game["points"][0] == 1
        with client.websocket_connect(f"/api/games/{code}") as ws:
            ws.send_json(dict(token=token))
            frame = ws.receive_json()
            assert frame["rev"] == len(saved["moves"]) and frame["player"] == 0


def test_only_seats_see_a_game(tmp_path: Path) -> None:
    with TestClient(app(tmp_path)) as client:
        code, token = start(client)
    (tmp_path / "secret.json").write_text(json.dumps(dict(tokens={"x": 0})), encoding="utf-8")
    with TestClient(app(tmp_path)) as client:
        assert unfinished(client, {code: "wrong", "../secret": "x", "00000000": token}) == []
        assert client.post(f"/api/games/{code}/delete", json=dict(token="wrong")).status_code == 403
        assert client.post("/api/games/..%2Fsecret/delete", json=dict(token="x")).status_code >= 400
        assert len(unfinished(client, {code: token})) == 1


def test_only_the_host_deletes(tmp_path: Path) -> None:
    with TestClient(app(tmp_path)) as client:
        seats = ["human", "human", "random"]
        game = client.post("/api/games", json=dict(seats=seats, remote=[1], seed=5)).json()
        guest = client.post("/api/join", json=dict(code=game["id"] + "-" + next(iter(game["invites"])))).json()
        [host], [friend] = game["tokens"], guest["tokens"]
        url = f"/api/games/{game['id']}/delete"
        assert client.post(url, json=dict(token=friend)).status_code == 403
        with client.websocket_connect(f"/api/games/{game['id']}") as ws:
            ws.send_json(dict(token=friend))
            ws.receive_json()
            assert client.post(url, json=dict(token=host)).status_code == 200
            assert ws.receive()["code"] == 4403
        assert not (tmp_path / "saves" / f"{game['id']}.json").exists()
        assert client.post(url, json=dict(token=host)).status_code == 403


def test_a_damaged_save_harms_nothing_else(tmp_path: Path) -> None:
    with TestClient(app(tmp_path)) as client:
        code, token = start(client)
    path = tmp_path / "saves" / f"{code}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["summary"]  # as older versions saved it
    path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "saves" / "0000000A.json").write_text("{", encoding="utf-8")
    data["moves"] = [10**6]
    (tmp_path / "saves" / "0000000B.json").write_text(json.dumps(data), encoding="utf-8")
    with TestClient(app(tmp_path)) as client:
        games = {code: token, "0000000A": token, "0000000B": token}
        assert [game["id"] for game in unfinished(client, games)] == [code]


def test_continue_from_the_lobby(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DIST / "index.html").is_file():
        pytest.skip("Build web before running Playwright")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    port = 0

    def serve() -> tuple[uvicorn.Server, Thread]:
        nonlocal port
        server = uvicorn.Server(uvicorn.Config(app(tmp_path), port=port, host="127.0.0.1", log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        deadline = monotonic() + 20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        port = server.servers[0].sockets[0].getsockname()[1]
        return server, thread

    def stop(running: tuple[uvicorn.Server, Thread]) -> None:
        running[0].should_exit = True
        running[1].join(10)

    running = serve()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            url = f"http://127.0.0.1:{port}/"
            resume = page.get_by_role("button", name="Continue your last game")
            page.goto(url)
            expect(page.get_by_role("button", name="Start game")).to_be_enabled(timeout=15000)
            expect(resume).to_have_count(0)
            page.get_by_role("button", name="Start game").press("Enter")
            page.locator(".target").first.press("Enter")
            expect(page.get_by_text("Connect a road")).to_be_visible()
            # Close the tab and the app, then open both again.
            page.goto("about:blank")
            stop(running)
            running = serve()
            page.goto(url)
            expect(resume).to_contain_text("you 1, best rival 0")
            resume.press("Enter")
            expect(page.get_by_text("Connect a road")).to_be_visible(timeout=15000)

            page.get_by_role("button", name="Lobby", exact=True).click()
            page.get_by_role("dialog").get_by_role("button", name="Return to lobby").click()
            page.get_by_role("button", name="Manage unfinished games").click()
            dialog = page.get_by_role("dialog", name="Unfinished games")
            dialog.get_by_role("button", name="Delete the game").click()
            assert list((tmp_path / "saves").glob("*.json"))
            dialog.get_by_role("button", name="Really delete the game").click()
            expect(dialog).to_have_count(0)
            expect(resume).to_have_count(0)
            assert not list((tmp_path / "saves").glob("*.json"))
            assert not errors, errors
            browser.close()
    finally:
        stop(running)
