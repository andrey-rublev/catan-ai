"""A saved game's island can be played again from its replay, with the same board rules."""
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright
import pytest
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.history import Replay, capture
from catan.server.room import Config, Room

SEATS = ["army", "port", "road", "city"]
CODE = "15A00000"


@pytest.fixture(scope="module")
def replay() -> Replay:
    room = Room(Config(seed=1729, seats=SEATS, separate_red=False), CODE, 42)
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
    return capture(room)[0]


def test_the_lobby_preview_matches_the_replay(replay: Replay, tmp_path: Path) -> None:
    replay.save(tmp_path, CODE)
    with TestClient(create_app(games=tmp_path)) as client:
        saved = client.get(f"/api/history/{CODE}").json()
        island = dict(seed=saved["seed"], separate_red=saved["separate_red"])
        assert island == dict(seed=1729, separate_red=False)
        assert client.get("/api/board", params=island).json() == saved["board"]


def test_play_from_a_replay(replay: Replay, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DIST / "index.html").is_file():
        pytest.skip("Build web before running Playwright")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    replay.save(tmp_path, CODE)
    # An imported game can hold a seed that the lobby cannot show.
    replay.model_copy(update=dict(seed=-5, date="2020-01-01T00:00:00+00:00")).save(tmp_path, "15A00001")
    server = uvicorn.Server(uvicorn.Config(create_app(games=tmp_path), port=0,
                                           host="127.0.0.1", log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        port = server.servers[0].sockets[0].getsockname()[1]
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/")
            seed = page.get_by_label("Board seed")
            touch = page.get_by_role("switch", name="Allow 6s and 8s to touch")
            note = page.get_by_text("This is the island from your replay")
            play = page.get_by_role("button", name="Play this island")
            expect(touch).to_have_attribute("aria-checked", "false")

            def open_replay(index: int) -> None:
                page.get_by_label("Game history").click()
                page.locator(".record button").nth(index).click()
                expect(page.get_by_label("Replay move", exact=True)).to_be_visible()

            open_replay(1)
            expect(play).to_have_count(0)
            page.get_by_role("button", name="Lobby", exact=True).click()
            expect(note).to_have_count(0)

            open_replay(0)
            play.press("Enter")
            expect(note).to_be_focused()
            expect(seed).to_have_value("1729")
            expect(touch).to_have_attribute("aria-checked", "true")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            # The note must not outlive its island.
            touch.click()
            expect(note).to_have_count(0)
            touch.click()
            expect(note).to_be_visible()

            with page.expect_request("**/api/games") as sent:
                page.get_by_role("button", name="Start game").press("Enter")
            setup = sent.value.post_data_json
            assert (setup["seed"], setup["separate_red"]) == (1729, False)
            expect(page.get_by_label("Coach mode")).to_be_visible(timeout=15000)
            # Leaving that game brings back a normal lobby on a new island.
            page.get_by_role("button", name="Lobby", exact=True).click()
            page.get_by_role("dialog").get_by_role("button", name="Return to lobby").click()
            expect(seed).not_to_have_value("1729")
            expect(note).to_have_count(0)
            assert not errors, errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)
