"""Pressing a move twice before the server answers must play it once, without an error."""
from __future__ import annotations

from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Iterator

import pytest
import uvicorn

from catan.server.app import DIST, create_app


@pytest.fixture
def server(tmp_path: Path) -> Iterator[str]:
    if not (DIST / "index.html").exists():
        pytest.skip("build web")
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
        thread.join(20)


# Hold every server message back, as a slow connection would, and record the moves sent.
SLOW = """
    localStorage.setItem('tidehold:settings', JSON.stringify({delay: 150, motion: 'off'}))
    window.sent = []
    const Real = WebSocket
    window.WebSocket = class extends Real {
        send(data) {
            const message = JSON.parse(data)
            if ('action' in message) window.sent.push(message)
            if (window.lose && 'action' in message) { window.lose = false; this.close(); return }
            super.send(data)
        }
        set onmessage(fn) { super.onmessage = e => setTimeout(() => fn(e), 400) }
    }
    window.WebSocket.OPEN = Real.OPEN
"""


def test_double_move(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pw = pytest.importorskip("playwright.sync_api")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    with pw.sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        page.set_default_timeout(10000)
        page.add_init_script(SLOW)
        page.goto(server)
        page.get_by_role("button", name="Start game").click()
        site = page.locator(".target[tabindex='0']")
        site.focus()
        page.keyboard.press("Enter")
        page.keyboard.press("Enter")
        page.locator(".turn", has_text="Connect a road").wait_for()
        page.wait_for_timeout(600)  # A refusal would arrive after the first answer.
        assert [m["rev"] for m in page.evaluate("sent")] == [0]
        assert not page.locator(".notice").count()

        # A move lost with its connection can be played again after reconnecting.
        page.evaluate("window.lose = true")
        site.focus()
        page.keyboard.press("Enter")
        page.locator(".waiting").wait_for()
        site.wait_for()
        site.focus()
        page.keyboard.press("Enter")
        page.locator(".turn", has_not_text="Connect a road").wait_for()
        assert [m["rev"] for m in page.evaluate("sent")] == [0, 1, 1]
        browser.close()
