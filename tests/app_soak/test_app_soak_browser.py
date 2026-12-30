"""Opt-in end-to-end games against three Hard seats, or TIDEHOLD_LEVEL, on a private local server.

Set TIDEHOLD_URL to play them on a server that is already running, such as the packaged app.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Iterator

import pytest
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.history import capture
from catan.server.room import Config, Room
from catan.server.soak import available

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    if url := os.getenv("TIDEHOLD_URL"):
        yield url
        return
    if not (DIST / "index.html").exists():
        pytest.skip("build web")
    monkeypatch.setattr("secrets.randbits", lambda bits: 42)
    server = uvicorn.Server(uvicorn.Config(create_app(games=tmp_path), host="127.0.0.1",
                                           port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/"
    finally:
        server.should_exit = True
        thread.join(180)
        assert not thread.is_alive()


@pytest.fixture
def chromium(monkeypatch: pytest.MonkeyPatch) -> Iterator[Browser]:
    pw = pytest.importorskip("playwright.sync_api")
    cache = DIST.parent / ".review" / "browsers"
    if cache.exists() and not os.getenv("PLAYWRIGHT_BROWSERS_PATH"):
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    with pw.sync_playwright() as driver:
        try:
            browser = driver.chromium.launch()
        except pw.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("install Chromium")
            raise
        yield browser
        browser.close()


def test_app_soak_hidden_points(server: str, chromium: Browser, tmp_path: Path) -> None:
    if os.getenv("TIDEHOLD_URL"):
        pytest.skip("needs a private games folder")
    # Blue has three hidden points when Gold builds the winning settlement.
    room = Room(Config(seats=["heuristic"] * 3, seed=5), "AA000000", 5)
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
    replay, _ = capture(room)
    assert replay.scores[1] - replay.steps[-1].visible_vp[1] == 3
    replay.save(tmp_path, room.code)
    page = chromium.new_page()
    page.goto(server)
    page.get_by_role("button", name="Game history").click()
    page.locator(".record button").click()
    page.locator(".moment").first.wait_for()
    assert "Blue +3 VP" not in page.locator(".chart").inner_text()


@pytest.mark.skipif(not os.getenv("APP_SOAK_BROWSER"), reason="opt-in Chromium games")
@pytest.mark.parametrize("mode,width,height,seed", [
    ("mouse", 1440, 900, 1729), ("phone", 390, 844, 1730), ("keyboard", 768, 1024, 1731),
])
def test_app_soak_browser(server: str, mode: str, width: int, height: int, seed: int,
                          chromium: Browser) -> None:
    external = bool(os.getenv("TIDEHOLD_URL"))
    level = os.getenv("TIDEHOLD_LEVEL", "neural")
    if not external and not any(map(available, ("torch", "portable"))):
        pytest.skip("install v6a-trader")
    page = chromium.new_page(viewport=dict(width=width, height=height), has_touch=mode == "phone")
    page.set_default_timeout(10000)
    errors, frames = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    def received(raw: str) -> None:
        frame = json.loads(raw)
        if frame.get("seats") != ["human", level, level, level] or not all(frame["search"][1:]):
            errors.append(frame.get("error", "trained seat unavailable"))
        frames[:] = [frame]

    page.on("websocket", lambda ws: ws.on("framereceived", received))
    page.add_init_script("""
        localStorage.setItem('tidehold:settings', JSON.stringify({delay:150, motion:'off'}))
        function checkWidth() {
            if (document.documentElement.scrollWidth > innerWidth)
                console.error('Horizontal overflow ' + document.documentElement.scrollWidth)
            else requestAnimationFrame(checkWidth)
        }
        addEventListener('DOMContentLoaded', checkWidth)
    """)
    page.goto(server)
    key = page.keyboard.press
    loc = page.locator

    def focus(target: Locator) -> None:
        target.wait_for()
        for _ in range(60):
            if target.evaluate("el => document.activeElement === el"):
                return
            key("Tab")
        pytest.fail(f"unreachable by Tab: {target}")

    def activate(target: Locator) -> None:
        assert not errors, errors
        if mode == "keyboard":
            focus(target)
            key("Enter")
        elif mode == "phone":
            target.tap()
        else:
            target.click()

    def button(name: str) -> None:
        activate(page.get_by_role("button", name=name, exact=True))

    def shot(stage: str) -> None:
        folder = Path("runs/app_soak" if external else "docs/img/app_soak")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{mode}-{stage}.jpg"
        page.screenshot(path=path, quality=85)

    for seat in range(2, 5):
        select = page.get_by_label(f"Seat {seat} player")
        if mode == "keyboard":
            focus(select)
            key("e" if level == "expert" else "h")
            if level == "expert":
                key("e")  # Easy also starts with E.
            assert select.input_value() == level
        else:
            select.select_option(level)
    field = page.get_by_label("Board seed")
    if mode == "keyboard":
        focus(field)
        key("Control+a")
        page.keyboard.type(str(seed))
    else:
        field.fill(str(seed))
    button("Start game")
    if mode == "mouse":
        button("Coach mode")
        loc(".coach .pick").first.wait_for()
    last, replies, sent = -1, 0, 0
    reloaded = False
    while True:
        deadline = monotonic() + 25
        # The server itself declines an offer that this seat cannot pay for.
        while not frames or frames[-1].get("rev") == last or frames[-1].get("forced") or not (
                frames[-1].get("actions") or frames[-1].get("scores")):
            assert not errors, errors
            assert monotonic() < deadline, (mode, last, page.locator("body").inner_text()[:500])
            page.wait_for_timeout(40)
        state = frames[-1]
        if state.get("scores"):
            break
        last = state["rev"]
        # The browser reports a message before the page shows it.
        loc(f".game[data-rev='{last}']").wait_for()
        if not reloaded and state["turn"] >= 25:
            frames.clear()
            page.reload()
            loc(".hand").wait_for()
            assert frames[-1] == state
            if mode == "mouse":
                button("Coach mode")
                loc(".coach .pick").first.wait_for()
            reloaded = True
        kinds = {a["kind"] for a in state["actions"]}
        if state["offer"]:
            replies += 1
            activate(loc("dialog .primary, dialog .secondary").last)
        elif "DISCARD" in kinds:
            activate(loc("dialog .secondary").first)
        elif "ROLL" in kinds:
            if state["turn"] == 29:
                if mode == "mouse":
                    loc(".coach .pick").first.wait_for()
                shot("turn")
            button("Roll dice")
        elif "END_TURN" in kinds:
            if "OFFER" in kinds and sent < 3:
                button("Trade")
                button("Send offer")
                sent += 1
            elif "BUY_DEV" in kinds:
                if mode == "phone":
                    button("Build")
                button("Dev card")
            else:
                button("End turn")
        else:
            target = loc(".target[tabindex='0']")
            activate(loc(".spot-picker .place") if mode == "phone" else target)
            if "MOVE_ROBBER" in kinds and state["actions"][0]["b"] >= 0:
                activate(loc("dialog .secondary").first)
    print(mode, state["turn"], state["rev"], state["scores"], replies, sent, flush=True)
    assert reloaded and replies and sent
    loc(".recap-grid").wait_for()
    shot("recap")
    button("Replay game")
    button("Next move")
    button("Lobby")
    button("Player profile")
    loc(".rating").wait_for()
    button("Close")
    button("Puzzles")
    button("Play daily set")
    loc(".puzzle-question").wait_for()
    assert not errors, errors
