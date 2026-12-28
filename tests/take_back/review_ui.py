"""Manual screenshots and axe checks of taking back a move, on an isolated loopback server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import Page, expect, sync_playwright
import uvicorn

from catan.server.app import DIST, create_app

OUTPUT = Path("docs/img/take_back")
SIZES = [(1440, 900), (768, 1024), (390, 844)]
SEATS = ["human", "random", "random", "random"]


def start(page: Page, base: str, settings: dict) -> None:
    page.goto(base)
    game = page.evaluate("""s => fetch('/api/games', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify(s)}).then(r => r.json())""", dict(seats=SEATS, seed=1729, delay_ms=0))
    page.evaluate("""([s, g]) => { localStorage.setItem('tidehold:settings', JSON.stringify(s));
        localStorage.setItem('game:' + g.id, JSON.stringify(g)); location.hash = g.id }""", [settings, game])
    page.reload()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        server = uvicorn.Server(uvicorn.Config(create_app(games=Path(temp)), port=0,
                                               host="127.0.0.1", log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 20
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(.04)
            base = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/"
            with sync_playwright() as pw:
                page = pw.chromium.launch().new_page(reduced_motion="reduce")
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

                def check(shot: str) -> None:
                    page.wait_for_timeout(200)
                    page.screenshot(path=OUTPUT / f"{shot}.jpg", quality=85)
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), shot
                    page.add_script_tag(path=DIST.parent / "node_modules/axe-core/axe.min.js")
                    issues = page.evaluate("""async () => (await axe.run(document, {
                        runOnly:['wcag2a','wcag2aa','wcag21a','wcag21aa']
                    })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
                    assert not issues, (shot, issues)
                    print(shot, "ok", flush=True)

                for contrast in (False, True):
                    for width, height in SIZES:
                        page.set_viewport_size(dict(width=width, height=height))
                        start(page, base, dict(contrast=contrast, textSize=130 if contrast else 100,
                                               motion="off", delay=150))
                        back = page.get_by_role("button", name="Take back your last move")
                        spots = page.locator(".target")
                        expect(spots.first).to_be_visible()
                        expect(back).to_have_count(0)
                        height_before = page.locator(".turn").bounding_box()["height"]
                        spots.first.press("Enter")
                        expect(page.get_by_text("Connect a road")).to_be_visible()
                        expect(back).to_be_visible()
                        print("banner", height_before, page.locator(".turn").bounding_box()["height"])
                        check(f"{'contrast-' if contrast else ''}{width}")
                        back.click()
                        expect(page.get_by_text("Place a settlement")).to_be_visible()
                        expect(page.locator(".announcer").first).to_contain_text("You took back your last move.")
                        expect(back).to_have_count(0)
                        # The same again with the keyboard. After the road the bots are next.
                        page.locator(".target").nth(1).press("Enter")
                        expect(back).to_be_visible()
                        page.keyboard.press("Control+z")
                        expect(page.get_by_text("Place a settlement")).to_be_visible()
                        page.locator(".target").first.press("Enter")
                        expect(page.get_by_text("Connect a road")).to_be_visible()
                        page.locator(".target").first.press("Enter")
                        expect(back).to_have_count(0)
                assert not errors, errors
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
