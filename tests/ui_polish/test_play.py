"""Drive the production bundle through a real loopback server and browser."""
from collections.abc import Iterator
import json
import re
from threading import Thread
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import Browser, Page, Route, expect, sync_playwright

from catan.server.app import DIST, create_app


@pytest.fixture(scope="module")
def site() -> Iterator[str]:
    if not (DIST / "index.html").exists():
        pytest.skip("Build the UI with npm --prefix web run build to run browser tests")
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 15
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline, "UI server failed to start"
            sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    # Support a workspace-local install on machines with a restricted browser cache.
    local = DIST.parent / ".review" / "browsers"
    with pytest.MonkeyPatch.context() as env:
        if local.is_dir():
            env.setenv("PLAYWRIGHT_BROWSERS_PATH", str(local))
        with sync_playwright() as playwright:
            chromium = playwright.chromium.launch()
            yield chromium
            chromium.close()


def accelerate(route: Route) -> None:
    config = route.request.post_data_json
    route.continue_(post_data=json.dumps({**config, "delay_ms": 100}))


def resolve_forced_moves(page: Page) -> None:
    # A seven may require multiple discards and a victim choice before building.
    page.wait_for_function("""() => document.querySelector(
        'dialog .secondary, .target, .hand .primary:enabled'
    )""")
    while page.get_by_role("dialog", name="Discard", exact=False).count():
        dialog = page.get_by_role("dialog")
        previous = dialog.get_attribute("aria-label")
        dialog.locator(".secondary").first.press("Enter")
        page.wait_for_function(
            "old => document.querySelector('dialog')?.ariaLabel !== old", arg=previous
        )
    if page.locator(".target").count():
        page.locator(".target").first.press("Enter")
        page.wait_for_function("""() => document.querySelector(
            'dialog .secondary, .hand .primary:enabled'
        )""")
        if page.locator("dialog .secondary").count():
            page.locator("dialog .secondary").first.press("Enter")


@pytest.mark.parametrize("width,height", [(1440, 900), (768, 1024), (390, 844)])
def test_keyboard_game(browser: Browser, site: str, width: int, height: int) -> None:
    errors: list[str] = []
    page = browser.new_page(viewport={"width": width, "height": height},
                            reduced_motion="reduce" if width == 390 else "no-preference")
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.route("**/api/games", accelerate)
    try:
        page.goto(site)
        page.get_by_label("Board seed").fill("1729")
        page.get_by_role("button", name="2 players").click()
        page.get_by_role("button", name="Start game").press("Enter")
        sites = page.locator(".target")
        expect(sites.first).to_be_visible()
        expect(page.locator(".target:focus-visible")).to_have_count(1)
        first = page.locator(".target:focus").get_attribute("aria-label")
        page.keyboard.press("PageDown")
        assert first != page.locator(".target:focus").get_attribute("aria-label")
        page.keyboard.press("Home")
        page.keyboard.press("ArrowRight")
        expect(page.locator(".target:focus")).to_have_count(1)
        for round_number in (1, 2):
            expect(page.get_by_role("status")).to_contain_text(f"Setup {round_number} of 2")
            expect(page.locator(".target:focus")).to_have_accessible_name(
                re.compile("Build settlement")
            )
            page.keyboard.press("Enter")
            expect(page.get_by_role("status")).to_contain_text("Connect a road")
            expect(page.locator(".target:focus")).to_have_count(1)
            page.keyboard.press("Space")
            if round_number == 1:
                expect(page.get_by_role("status")).to_contain_text("Thinking")
                expect(sites).to_have_count(0)
                expect(page.get_by_role("status")).to_contain_text("Place a settlement")
        roll = page.get_by_role("button", name="Roll dice")
        end = page.get_by_role("button", name="End turn")
        for _ in range(3):
            expect(roll).to_be_enabled()
            roll.press("Enter")
            expect(roll).to_have_count(0)
            resolve_forced_moves(page)
            expect(end).to_be_enabled()
            expect(page.locator(".dice")).to_be_visible()
            if width == 390:
                assert page.evaluate("document.getAnimations().length") == 0
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert end.evaluate("e => e.getBoundingClientRect().bottom <= innerHeight")
            end.press("Enter")
        expect(roll).to_be_enabled()
        if width < 1000:
            page.get_by_role("button", name="Game log").press("Enter")
        expect(page.get_by_role("list", name="Recent moves")).to_contain_text("rolled")
        if width < 1000:
            page.keyboard.press("Escape")
            expect(page.get_by_role("dialog")).to_have_count(0)
        assert not errors
    finally:
        page.close()

