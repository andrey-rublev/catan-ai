"""Exercise the built app against a private loopback server."""
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import Page, expect, sync_playwright
import pytest
import uvicorn

from catan.server.app import DIST, create_app


def review(page: Page, name: str) -> None:
    if not os.getenv("PLAY_APP_REVIEW"):
        return
    output = DIST.parents[1] / "docs" / "img" / "play_app"
    output.mkdir(exist_ok=True, parents=True)
    for width, height in ((1440, 900), (768, 1024), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(220)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=output / f"{name}-{width}.jpg", full_page=True, quality=88)
        if script := os.getenv("PLAY_APP_AXE"):
            if not page.evaluate("!!window.axe"):
                page.add_script_tag(path=script)
            issues = page.evaluate("""async () => (await axe.run(document, {
                runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}
            })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
            assert not issues, (name, width, issues)


@pytest.mark.skipif(not (DIST / "index.html").exists(), reason="Build web first")
def test_play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
            page.set_default_timeout(6000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/")

            def press(name: str) -> None:
                page.get_by_role("button", name=name, exact=True).press("Enter")

            def place(kind: str) -> None:
                page.locator(f'.target[aria-label^="Build {kind}"]').first.press("Enter")

            press("Settings")
            page.get_by_label("AI move speed").select_option("150")
            page.get_by_label("Animations").select_option("light")
            for switch in page.locator("dialog [role=switch]").all():
                switch.press("Space")
            page.reload()
            press("Settings")
            expect(page.get_by_label("AI move speed")).to_have_value("150")
            expect(page.get_by_label("Animations")).to_have_value("light")
            expect(page.locator('dialog [aria-checked="true"]')).to_have_count(3)
            review(page, "settings")
            press("Close")
            press("Player profile")
            expect(page.locator(".rating")).to_contain_text("1000")
            review(page, "profile")
            press("Close")
            page.get_by_label("Board seed").fill("1729")
            press("Guided game")
            press("Hot-seat")
            expect(page.get_by_label("Seat 2 player")).to_have_value("local")
            expect(page.get_by_label("Seat 3 player")).to_have_value("heuristic")
            page.locator(".island").wait_for()
            review(page, "lobby")
            press("2 players")
            press("Start game")
            press("Show my hand")
            lesson = page.locator(".lesson")
            expect(lesson).to_contain_text("Choose a corner")
            review(page, "tutorial")
            place("settlement")
            expect(lesson).to_contain_text("Connect a road")
            press("Skip tutorial")
            expect(lesson).to_have_count(0)
            press("How to play")
            expect(page.locator(".reference")).to_contain_text("3 ore")
            press("Resume tutorial")
            expect(lesson).to_contain_text("Connect a road")
            place("road")
            expect(page.locator(".handoff")).to_contain_text("Pass to Blue")
            page.reload()
            expect(page.locator(".handoff")).to_contain_text("Pass to Blue")
            expect(page.locator(".hand,.development,.coach,.target,dialog")).to_have_count(0)
            review(page, "pass")
            press("Show my hand")
            expect(lesson).to_contain_text("Roll for resources")
            for _ in range(2):
                place("settlement")
                place("road")
            expect(page.locator(".handoff")).to_contain_text("Pass to Coral")
            expect(page.locator(".hand,.stock,.development")).to_have_count(0)
            press("Show my hand")
            place("settlement")
            place("road")
            press("Roll dice")
            expect(page.locator(".dice")).to_be_visible()
            expect(lesson).to_contain_text("Spend your cards")
            page.wait_for_function("document.querySelector('.target, .hand .primary:enabled') !== null")
            if page.locator(".target").count():
                page.locator(".target").first.press("Enter")
                page.wait_for_function("document.querySelector('dialog .secondary, .hand .primary:enabled') !== null")
                if page.locator("dialog .secondary").count():
                    page.locator("dialog .secondary").first.press("Enter")
            review(page, "turn")
            for _ in range(4):
                press("Next")
            press("Finish")
            press("End turn")
            press("Keep playing")
            press("End turn")
            page.get_by_role("dialog").get_by_role("button", name="End turn").press("Enter")
            expect(page.locator(".handoff")).to_contain_text("Pass to Blue")
            expect(page.locator(".hand,.stock,.development,dialog")).to_have_count(0)
            # The public board can stay up for bots, but not the previous
            # player's cards, legal moves, or analysis.
            press("Lobby")
            press("Return to lobby")
            # The lobby comes back with the hot-seat table for two.
            expect(page.get_by_label("Seat 2 player")).to_have_value("local")
            press("4 players")
            page.get_by_label("Seat 3 player").select_option("local")
            page.get_by_label("Seat 2 player").select_option("random")
            press("Settings")
            page.get_by_label("AI move speed").select_option("1100")
            press("Close")
            press("Start game")
            press("Show my hand")
            place("settlement")
            place("road")
            expect(page.get_by_text("Local hands are hidden.")).to_be_visible()
            expect(page.locator(".hand,.development,.target,.coach,.playback")).to_have_count(0)
            expect(page.locator(".handoff")).to_contain_text("Pass to Gold", timeout=10000)
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)
