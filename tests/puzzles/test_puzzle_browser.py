"""Exercise the built client with a private profile and a real loopback API."""
from collections.abc import Iterator
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest
from playwright.sync_api import Error, Page, expect, sync_playwright
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.puzzle_api import pack
from catan.server.puzzles import THEMES, load_game
from catan.server.views import action_data


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Page]:
    if not (DIST / "index.html").exists():
        pytest.skip("Build web first")
    cache = DIST.parent / ".review/browsers"
    if cache.exists():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    server = uvicorn.Server(uvicorn.Config(create_app(games=tmp_path), host="127.0.0.1",
                                           port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic()+20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    pytest.skip("Install Playwright Chromium")
                raise
            tab = browser.new_page(reduced_motion="reduce", has_touch=True,
                                   viewport={"width": 1440, "height": 900})
            errors = []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            port = server.servers[0].sockets[0].getsockname()[1]
            tab.goto(f"http://127.0.0.1:{port}/")
            tab.set_default_timeout(7000)
            yield tab
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)


def test_daily(page: Page) -> None:
    page.get_by_role("button", name="Puzzles", exact=True).click()
    page.get_by_text("Play daily set").click()
    page.locator(".puzzle-question").wait_for()
    board = page.locator('.target[tabindex="0"]')
    if not board.count():
        page.locator(".actions .primary:enabled, .cost:enabled, .card:enabled").first.click()
    else:
        board.click()
    if page.locator("dialog").count():
        page.locator("dialog .secondary").first.click()
    reveal = page.locator(".puzzle-reveal")
    expect(reveal).to_be_focused()
    page.get_by_text("Next puzzle").click()
    prompt = page.locator(".puzzle-question")
    expect(prompt).to_be_focused()
    for _ in range(30):
        page.keyboard.press("Tab")
        if page.locator(".target:focus, .actions .primary:focus, .cost:focus, .card:focus").count():
            break
    else:
        pytest.fail("No playable control reached by keyboard")
    page.keyboard.press("Enter")
    if page.locator("dialog").count():
        for _ in range(10):
            if page.locator("dialog .secondary:focus").count():
                break
            page.keyboard.press("Tab")
        page.keyboard.press("Enter")
    expect(reveal).to_be_focused()
    page.get_by_text("Show me").click()
    expect(page.get_by_text("Played", exact=True)).to_be_visible()
    page.get_by_text("Try again").click()
    expect(prompt).to_be_focused()


def test_practice_and_playback(page: Page) -> None:
    page.get_by_role("button", name="Puzzles", exact=True).click()
    for theme, name in THEMES.items():
        p = next(p for p in pack().values() if p["theme"] == theme)
        game = load_game(p)
        view = game.state.public_view(game.current_player)
        move = action_data(p["best"], view)
        page.locator(".practice").filter(has_text=name).click()
        page.locator(".puzzle-question").wait_for()
        if theme == "trade":
            page.get_by_role("button", name="Trade", exact=True).click()
            page.get_by_text(move["label"], exact=True).click()
        elif theme == "robber":
            page.locator(f'.target[data-tile="{move["a"]}"]').click()
            victim = ["Coral", "Blue", "Gold", "Violet"][move["b"]]
            page.locator("dialog .secondary").filter(has_text=victim).click()
        elif move["kind"] == "BUY_DEV":
            page.locator(".cost").filter(has_text="Dev card").click()
        else:
            if view.phase.name == "MAIN":
                piece = move["kind"].split("_")[1].title()
                page.locator(".cost").filter(has_text=piece).click()
            page.locator(f'.target[aria-label^="{move["label"]},"]').click()
        expect(page.locator("#verdict")).to_contain_text("Correct!")
        page.get_by_text("Show me").click()
        expect(page.get_by_text("Played", exact=True)).to_be_visible()
        if os.getenv("PUZZLES_REVIEW") and theme in ("robber", "trade", "endgame"):
            page.screenshot(path=f"docs/img/puzzles/{theme}-played.jpg", quality=89)
        page.get_by_role("button", name="All puzzles", exact=True).click()
    expect(page.get_by_text("6 solved", exact=True)).to_be_visible()


def audit(page: Page, name: str, width: int) -> None:
    if os.getenv("PUZZLES_REVIEW"):
        page.screenshot(path=f"docs/img/puzzles/{name}-{width}.jpg", quality=89, full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    violations = page.evaluate("""async () => (await axe.run()).violations
        .filter(v => ['critical','serious'].includes(v.impact))
        .map(v => [v.id, v.nodes.map(n => [n.target,n.failureSummary])])""")
    assert not violations, violations


def test_audit(page: Page) -> None:
    axe = DIST.parent / "node_modules/axe-core/axe.min.js"
    if not axe.exists():
        pytest.skip("Install web development dependencies for axe")
    review = os.getenv("PUZZLES_REVIEW")
    for contrast, palette in [(False, False), (True, True), (False, True), (True, False)]:
        if not review and contrast != palette:
            continue
        page.evaluate("""settings=>localStorage.setItem('tidehold:settings',JSON.stringify(settings))""",
                      dict(contrast=contrast, palette=palette, textSize=130 if contrast else 100))
        page.reload()
        page.add_script_tag(path=str(axe))
        for width, height in [(1440, 900), (768, 1024), (390, 844), (360, 740)]:
            if not review and width in (768, 390):
                continue
            page.set_viewport_size(dict(width=width, height=height))
            page.get_by_role("button", name="Puzzles", exact=True).click()
            page.locator(".practice").first.wait_for()
            prefix = ("contrast-" if contrast else "") + ("palette-" if palette else "")
            if review and not prefix:
                page.screenshot(path=f"docs/img/puzzles/menu-{width}.jpg", quality=89, full_page=True)
            page.locator(".practice").first.click()
            page.locator(".puzzle-question").wait_for()
            target = page.locator('.target[tabindex="0"]')
            target.wait_for()
            audit(page, prefix+"question", width)
            if width < 760:
                page.locator(".spot-picker .place").tap()
            else:
                target.click()
            expect(page.locator(".puzzle-reveal")).to_be_focused()
            audit(page, prefix+"reveal", width)
            page.get_by_text("Lobby", exact=True).click()
