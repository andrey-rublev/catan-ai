"""Manual screenshots and axe checks of the recap's dice luck, on an isolated loopback server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from catan.engine import Board
from catan.server.app import DIST, create_app
from catan.server.history import capture
from catan.server.luck import dice_luck
from catan.server.room import Config, Room

OUTPUT = Path("docs/img/dice_luck")
SEATS = ["army", "port", "road", "city"]


def nearly_finished(code: str, unusual: bool) -> Room:
    """The first island with, or without, unusual dice, five moves before its end."""
    for seed in range(1729, 1829):
        room = Room(Config(seed=seed, seats=SEATS, delay_ms=0), code, 42)
        while not room.game.is_over:
            room.advance(room.policies[room.game.current_player].choose(room.game))
        replay, _ = capture(room)
        luck = dice_luck(replay.steps, Board.generate(seed))
        found = any(abs(sum(got) - row["expected"]) > 2 * row["spread"]
                    for got, row in zip(replay.recap.earned, luck))
        if found == unusual:
            again = Room(Config(seed=seed, seats=SEATS, delay_ms=0), code, 42)
            for move in room.history[:-5]:
                again.advance(move)
            return again
    raise LookupError("No such game")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        saves = Path(temp) / "saves"
        saves.mkdir()
        rooms = {"usual": nearly_finished("FEE20000", False), "unusual": nearly_finished("FEE20001", True)}
        for room in rooms.values():
            room.save(saves)
        server = uvicorn.Server(uvicorn.Config(create_app(saves, games=Path(temp) / "games"), port=0,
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
                page.goto(base)
                for name, room in rooms.items():
                    session = dict(id=room.code, tokens=room.tokens, invites={})
                    page.evaluate("s => localStorage.setItem('game:'+s.id, JSON.stringify(s))", session)
                    for contrast in (False, True):
                        page.evaluate("s=>localStorage.setItem('tidehold:settings',JSON.stringify(s))",
                                      dict(contrast=contrast, textSize=130 if contrast else 100, motion="off"))
                        page.goto(base + "#" + room.code)
                        page.reload()
                        dialog = page.get_by_role("dialog", name="Game recap")
                        play = page.get_by_role("button", name="Play", exact=True)
                        expect(dialog.or_(play).first).to_be_visible(timeout=20000)
                        if not dialog.is_visible():
                            play.press("Enter")
                        note = dialog.locator(".luck-note")
                        expect(note).to_contain_text("Unusual this game" if name == "unusual" else
                                                     "within the usual range", timeout=45000)
                        page.add_script_tag(path=DIST.parent / "node_modules/axe-core/axe.min.js")
                        for width, height in [(1440, 900), (768, 1024), (390, 844)]:
                            page.set_viewport_size(dict(width=width, height=height))
                            note.scroll_into_view_if_needed()
                            page.wait_for_timeout(200)
                            shot = f"{name}-{'contrast-' if contrast else ''}{width}"
                            page.screenshot(path=OUTPUT / f"{shot}.jpg", quality=85)
                            assert page.evaluate("""() => { const d = document.querySelector('dialog')
                                return d.scrollWidth <= d.clientWidth
                                    && document.documentElement.scrollWidth <= innerWidth }"""), shot
                            issues = page.evaluate("""async () => (await axe.run(document, {
                                runOnly:['wcag2a','wcag2aa','wcag21a','wcag21aa']
                            })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
                            assert not issues, (shot, issues)
                            print(shot, "ok", flush=True)
                assert not errors, errors
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
