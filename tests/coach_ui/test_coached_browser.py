"""Exercise the production UI with a live coach request and keyboard play."""
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import pytest
import uvicorn

from catan.server.app import DIST, create_app


def test_coached_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DIST / "index.html").is_file():
        pytest.skip("Build web before running Playwright")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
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
            page.get_by_label("Board seed").fill("1729")
            page.get_by_label("Seat 2 player").select_option("raider")
            page.get_by_role("switch", name="Player trading").click()
            page.get_by_role("button", name="Start game").press("Enter")
            toggle = page.get_by_label("Coach mode")
            toggle.press("Space")
            expect(toggle).to_have_attribute("aria-pressed", "true")
            expect(page.locator(".pick")).to_have_count(3, timeout=60000)
            expect(page.locator(".coach-pin")).to_have_count(3)
            page.locator(".pick").nth(1).press("Enter")
            expect(page.locator(".pick").nth(1)).to_have_attribute("aria-pressed", "true")
            page.locator('.target[aria-label*="coach pick 2"]').press("Enter")
            expect(page.locator(".pick").first).to_contain_text("Build road", timeout=15000)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            toggle.press("Space")
            expect(page.locator(".coach-pin")).to_have_count(0)
            page.locator(".target").first.press("Space")
            expect(page.get_by_role("status")).to_contain_text("Thinking")
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)
