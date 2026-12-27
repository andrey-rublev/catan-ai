"""Manual keyboard, screenshot and axe checks with the real Hard AI against an isolated loopback server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

from playwright.sync_api import Page, expect, sync_playwright
import uvicorn

from catan.server import openings
from catan.server.app import DIST, create_app
from tests.own_mistakes.review_ui import tab_to

OUTPUT = Path("docs/img/openings_practice")


def capture(page: Page, name: str) -> None:
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(130)
    page.screenshot(path=OUTPUT / f"{name}.jpg", quality=85, full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
    issues = page.evaluate("""async () => (await axe.run(document, {
        runOnly:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']
    })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
    assert not issues, (name, issues)
    print(name, "ok", flush=True)


def check(page: Page, base: str) -> None:
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.set_default_timeout(15000)
    page.goto(base)
    for contrast in (False, True):
        for width, height in [(1440, 900), (768, 1024), (390, 844)]:
            name = ("contrast-" if contrast else "") + str(width)
            page.set_viewport_size(dict(width=width, height=height))
            page.evaluate("s=>localStorage.setItem('tidehold:settings',JSON.stringify(s))",
                          dict(contrast=contrast, motion="off"))
            page.reload()
            page.add_script_tag(path=DIST.parent / "node_modules/axe-core/axe.min.js")
            page.get_by_role("button", name="Puzzles", exact=True).press("Enter")
            tab_to(page, ".fresh-card button")
            capture(page, "menu-" + name)
            page.keyboard.press("Enter")
            expect(page.locator(".puzzle-question")).to_be_focused()
            expect(page.locator(".puzzle-step")).to_have_text("Practice 1 · Fresh islands")
            tab_to(page, ".target")
            capture(page, "question-" + name)
            page.keyboard.press("Enter")
            expect(page.locator(".puzzle-reveal")).to_be_focused()
            expect(page.locator(".puzzle-reveal")).to_contain_text("(you)")
            expect(page.locator(".puzzle-reveal")).not_to_contain_text("Rating")
            capture(page, "answer-" + name)
            page.get_by_role("button", name="Show me").press("Enter")
            expect(page.get_by_role("button", name="Played")).to_be_disabled()
            page.get_by_role("button", name="Next island").press("Enter")
            expect(page.locator(".puzzle-step")).to_have_text("Practice 2 · Fresh islands")
            page.get_by_role("button", name="Lobby", exact=True).press("Enter")
    assert not errors, errors
    print("Keyboard, axe and console OK", flush=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    keys = iter(f"{seed}-{seed % 8}" for seed in range(31, 1000))
    with TemporaryDirectory() as temp, patch.object(openings, "new_id", lambda: next(keys)):
        server = uvicorn.Server(uvicorn.Config(create_app(games=Path(temp)), port=0,
                                               host="127.0.0.1", log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 20
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(.04)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(args=["--renderer-process-limit=1"])
                port = server.servers[0].sockets[0].getsockname()[1]
                check(browser.new_page(reduced_motion="reduce"), f"http://127.0.0.1:{port}")
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
