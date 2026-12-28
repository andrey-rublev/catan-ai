"""Manual screenshots and axe checks of "Play this island", on an isolated loopback server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.history import capture
from catan.server.room import Config, Room

OUTPUT = Path("docs/img/play_island")
SIZES = [(1440, 900), (768, 1024), (390, 844)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    room = Room(Config(seed=1729, seats=["army", "port", "road", "city"]), "15A00000", 42)
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
    with TemporaryDirectory() as temp:
        capture(room)[0].save(Path(temp), room.code)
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
                        page.goto(base)
                        page.evaluate("s=>localStorage.setItem('tidehold:settings',JSON.stringify(s))",
                                      dict(contrast=contrast, textSize=130 if contrast else 100, motion="off"))
                        page.reload()
                        page.get_by_label("Game history").click()
                        page.locator(".record button").first.click()
                        play = page.get_by_role("button", name="Play this island")
                        play.scroll_into_view_if_needed()
                        name = f"{'contrast-' if contrast else ''}{width}"
                        check(f"replay-{name}")
                        play.click()
                        expect(page.get_by_text("This is the island from your replay")).to_be_focused()
                        expect(page.locator(".lobby .island")).to_be_visible()
                        check(f"lobby-{name}")
                assert not errors, errors
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
