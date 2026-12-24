"""Restart a finished table from its recap, and find the last lineup in the lobby."""
from collections.abc import Iterator
import json
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import Error, Page, expect, sync_playwright

from catan.server import history
from catan.server.app import DIST, create_app
from catan.server.room import Config, Room

SETUP = dict(seats=["army", "port", "road", "city"], remote=[], colors=[2, 1, 0, 3], delay_ms=0, seed=1729,
             separate_red=False, player_trades=False, checkpoint=None)


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Page]:
    """The lobby, with two finished games in this browser: FEED0000 knows its setup, FEED0001 is older."""
    if not (DIST / "index.html").exists():
        pytest.skip("Build web first")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    saves, sessions = tmp_path / "saves", []
    saves.mkdir()
    for code, extra in (("FEED0000", dict(setup=SETUP)), ("FEED0001", {})):
        room = Room(Config(**SETUP), code, 42)
        while not room.game.is_over:
            room.advance(room.policies[room.game.current_player].choose(room.game))
        room.save(saves)
        history.capture(room)[0].save(tmp_path / "archive", code)  # As the server does.
        sessions.append(dict(id=code, tokens=room.tokens, invites={}, **extra))
    server = uvicorn.Server(uvicorn.Config(create_app(saves, games=tmp_path / "archive"),
                                           host="127.0.0.1", port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        port = server.servers[0].sockets[0].getsockname()[1]
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    pytest.skip("Install Playwright Chromium")
                raise
            tab = browser.new_page(reduced_motion="reduce")
            errors = []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            tab.goto(f"http://127.0.0.1:{port}/")
            tab.evaluate("""sessions => sessions.forEach(s =>
                localStorage.setItem('game:'+s.id, JSON.stringify(s)))""", sessions)
            yield tab
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)


def finished(page: Page, code: str):
    page.goto(page.url.split("#")[0] + "#" + code)
    page.reload()
    recap = page.get_by_role("dialog", name="Game recap")
    expect(recap).to_be_visible(timeout=20000)
    return recap


@pytest.mark.parametrize("name", ["Same island", "Play again"])
def test_restart(page: Page, name: str) -> None:
    recap = finished(page, "FEED0000")
    with page.expect_request("**/api/games") as sent:
        recap.get_by_role("button", name=name, exact=True).press("Enter")
    body = sent.value.post_data_json
    delay, seed = body.pop("delay_ms"), body.pop("seed")
    assert body == {k: v for k, v in SETUP.items() if k not in ("delay_ms", "seed")}
    assert delay == 550  # The speed setting of this browser, not the old table's.
    assert (seed == SETUP["seed"]) == (name == "Same island")
    # A new table is open, not the finished one, and it can be restarted too.
    expect(recap).to_have_count(0)
    expect(page.get_by_role("button", name="Step", exact=True)).to_be_visible()
    expect(page.locator(".piece")).to_have_count(0)
    code = page.evaluate("location.hash.slice(1)")
    assert code != "FEED0000"
    assert json.loads(page.evaluate("code => localStorage.getItem('game:' + code)", code))["setup"]["seed"] == seed


def test_restart_failure_keeps_the_recap(page: Page) -> None:
    recap = finished(page, "FEED0000")
    page.route("**/api/games", lambda route: route.fulfill(status=200, body="no table"))
    recap.get_by_role("button", name="Play again").click()
    expect(recap.get_by_role("alert")).to_be_visible()
    expect(recap.get_by_role("button", name="Play again")).to_be_enabled()


def test_older_game_returns_to_the_lobby(page: Page) -> None:
    recap = finished(page, "FEED0001")
    expect(recap.get_by_role("button", name="Same island")).to_have_count(0)
    recap.get_by_role("button", name="Play again").click()
    expect(page.get_by_role("heading", name="New game")).to_be_visible()


def test_lobby_remembers_the_last_lineup(page: Page) -> None:
    page.get_by_role("button", name="3 players").click()
    page.get_by_label("Seat 1 player").select_option("raider")  # You move to seat 2.
    page.get_by_label("Seat 1 color").select_option("3")
    page.get_by_role("switch", name="Player trading").click()
    page.get_by_role("button", name="Start game").click()
    expect(page.locator(".game")).to_be_visible()
    lobby = page.url.split("#")[0]
    page.goto(lobby)
    page.reload()
    expect(page.get_by_label("Seat 1 player")).to_have_value("raider")
    expect(page.get_by_label("Seat 2 player")).to_have_value("you")
    expect(page.get_by_label("Seat 1 color")).to_have_value("3")
    expect(page.get_by_label("Seat 4 player")).to_have_count(0)
    expect(page.get_by_role("switch", name="Player trading")).not_to_be_checked()


@pytest.mark.parametrize("saved", ["not json", "null", '{"roles": ["you", "wizard", "random", "random"]}',
                                   '{"roles": ["random", "random", "random", "you"], "count": 3}',
                                   '{"palette": [0, 0, 1, 2]}'])
def test_unusable_lineup_gives_a_fresh_lobby(page: Page, saved: str) -> None:
    page.evaluate("text => localStorage.setItem('tidehold:lineup', text)", saved)
    page.reload()
    for seat, role in enumerate(["you", "heuristic", "heuristic", "heuristic"], 1):
        expect(page.get_by_label(f"Seat {seat} player")).to_have_value(role)
        expect(page.get_by_label(f"Seat {seat} color")).to_have_value(str(seat - 1))


@pytest.mark.skipif(not os.getenv("PLAY_AGAIN_REVIEW"), reason="Set PLAY_AGAIN_REVIEW to a folder for screenshots")
def test_review(page: Page) -> None:
    recap = finished(page, "FEED0000")
    for width, height in ((1440, 900), (768, 1024), (390, 844)):
        page.set_viewport_size(dict(width=width, height=height))
        recap.get_by_role("button", name="Play again").scroll_into_view_if_needed()
        page.screenshot(path=Path(os.environ["PLAY_AGAIN_REVIEW"]) / f"again-{width}.png")
