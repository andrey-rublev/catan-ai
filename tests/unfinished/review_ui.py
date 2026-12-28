"""Manual screenshots and axe checks of the unfinished games in the lobby, on an isolated loopback server."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.room import Config, Room

OUTPUT = Path("docs/img/unfinished")
SIZES = [(1440, 900), (768, 1024), (390, 844)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        saves, sessions = Path(temp) / "saves", []
        saves.mkdir()
        for i, (moves, seats) in enumerate(((140, ["neural", "human", "expert", "raider"]), (9, ["heuristic"] * 4),
                                            (60, ["human", "human", "random"]))):
            room = Room(Config(seed=1729 + i, seats=["random" if s != "human" else s for s in seats]), f"15A0000{i}", i)
            rng = Random(i)
            while len(room.history) < moves:
                room.advance(rng.choice(room.game.legal_actions()))
            room.config.seats = seats  # only the names matter here
            room.save(saves)
            sessions.append(dict(id=room.code, tokens=room.tokens, invites={}))
        server = uvicorn.Server(uvicorn.Config(create_app(saves, games=Path(temp)), port=0,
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
                        page.evaluate("""([s, games]) => { localStorage.setItem('tidehold:settings', JSON.stringify(s))
                            for (const g of games) localStorage.setItem('game:' + g.id, JSON.stringify(g)) }""",
                                      [dict(contrast=contrast, textSize=130 if contrast else 100, motion="off"), sessions])
                        page.reload()
                        name = f"{'contrast-' if contrast else ''}{width}"
                        resume = page.get_by_role("button", name="Continue your last game")
                        expect(resume).to_be_visible()
                        expect(page.locator(".lobby .island")).to_be_visible()
                        resume.scroll_into_view_if_needed()
                        check(f"lobby-{name}")
                        page.get_by_role("button", name="All 3 unfinished games").click()
                        page.get_by_role("button", name="Delete the game").first.click()
                        check(f"list-{name}")
                assert not errors, errors
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
