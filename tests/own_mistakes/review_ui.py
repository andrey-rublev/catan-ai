"""Manual keyboard, screenshot and axe checks against an isolated loopback server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import Page, expect, sync_playwright
import uvicorn

from catan.engine import Phase
from catan.server import coach, habits, history, mistakes
from catan.server.views import action_data
from catan.server.app import create_app, DIST
from catan.server.room import Config, Room

OUTPUT = Path("docs/img/own_mistakes")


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


def tab_to(page: Page, selector: str) -> None:
    for _ in range(48):
        if page.locator(selector + ":focus").count():
            return
        page.keyboard.press("Tab")
    raise AssertionError(selector)


def check(page: Page, directory: Path, base: str) -> None:
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.set_default_timeout(7500)
    page.goto(base)
    page.context.request.get(base + "/api/puzzles/mistakes")
    cookie = next(c["value"] for c in page.context.cookies() if c["name"] == habits.COOKIE)
    owner = habits._digest(cookie)
    room = Room(Config(seats=["human", "random", "random", "random"], seed=42), "12345678", 7)
    legal = room.game.legal_actions()
    v = room.game.state.public_view(0)
    p = mistakes.Position(view=v, legal=legal, played=legal[0], better=legal[14],
                          chances=(.19, .32), reason=coach.reason(v, legal[14]))
    def enter() -> None:
        page.keyboard.press("Enter")

    for contrast in (False, True):
        for width, height in [(1440, 900), (768, 1024), (390, 844)]:
            prefix = ("contrast-" if contrast else "") + str(width)
            page.set_viewport_size(dict(width=width, height=height))
            page.evaluate("""s=>localStorage.setItem('tidehold:settings',JSON.stringify(s))""",
                          dict(contrast=contrast, motion="off"))
            page.reload()
            page.add_script_tag(path=DIST.parent / "node_modules/axe-core/axe.min.js")
            if not contrast and width == 1440:
                page.get_by_role("button", name="Puzzles", exact=True).press("Enter")
                expect(page.locator(".mistakes-card")).to_contain_text("four-seat solo")
                capture(page, "empty")
                page.get_by_role("button", name="Lobby", exact=True).press("Enter")
            mistakes.add(directory, owner, [p])
            page.get_by_role("button", name="Puzzles", exact=True).press("Enter")
            expect(page.locator(".mistakes-card")).to_contain_text("1 due")
            tab_to(page, ".mistakes-card .primary")
            capture(page, "menu-" + prefix)
            enter()
            expect(page.locator(".puzzle-question")).to_be_focused()
            tab_to(page, ".target")
            capture(page, "question-" + prefix)
            if contrast:
                page.keyboard.press("ArrowRight")
            enter()
            expect(page.locator(".mistakes-result")).to_be_focused()
            expect(page.locator("#comparison")).to_contain_text("19.0%")
            expect(page.locator("#comparison")).to_contain_text("32.0%")
            capture(page, "answer-" + prefix)
            tab_to(page, ".mistakes-result .primary")
            enter()
            expect(page.locator("#mistakes-title")).to_be_focused()
            tab_to(page, ".mistakes-card .secondary")
            enter()
            expect(page.locator(".mistakes-list")).to_be_visible()
            tab_to(page, ".mistakes-list button")
            if width == 390:
                capture(page, "manage-" + prefix)
            enter()
            expect(page.locator(".mistakes-card")).to_contain_text("four-seat solo")
            expect(page.locator("#mistakes-title")).to_be_focused()
            page.get_by_role("button", name="Lobby", exact=True).press("Enter")
    # Exercise an obligatory modal and the stored better answer.
    state = room.game.state
    state.phase = Phase.DISCARD
    state.resources[0] = [4, 4, 0, 0, 0]
    state.bank[:2] = [15, 15]
    state.pending_discards[0] = 4
    moves = room.game.legal_actions()
    card = mistakes.Position(view=state.public_view(0), legal=moves, played=moves[1],
                             better=moves[0], chances=(.2, .3), reason=coach.reason(v, moves[0]))
    mistakes.add(directory, owner, [card])
    page.get_by_role("button", name="Puzzles", exact=True).press("Enter")
    page.locator(".mistakes-card .primary").press("Enter")
    page.locator("dialog .secondary").first.press("Enter")
    expect(page.locator("#verdict")).to_have_text("Correct!")
    expect(page.locator(".mistakes-result")).to_be_focused()
    page.locator(".mistakes-result .primary").press("Enter")
    expect(page.locator(".mistakes-card")).to_contain_text("0 due")

    data = habits._read(directory / habits.FILE)
    for review in data.values():
        review.owner = owner
    habits._write(directory / habits.FILE, data)
    items = mistakes._read(directory)
    for entry in items.values():
        entry.owner = owner
    mistakes._write(directory, items)
    page.evaluate("""session=>localStorage.setItem('game:'+session.id, JSON.stringify(session))""",
                  dict(id=room.code, tokens={"local": 0}, invites={}))
    page.goto(base + "/#" + room.code)
    page.reload()
    page.get_by_role("button", name="Practice your mistakes").press("Enter")
    expect(page.locator("#mistakes-title")).to_be_focused()
    expect(page.locator(".mistakes-card")).to_contain_text("1 due")
    page.get_by_role("button", name="Lobby", exact=True).press("Enter")
    page.get_by_role("button", name="Player profile").press("Enter")
    page.locator(".habit-delete").press("Enter")
    expect(page.get_by_role("dialog", name="Delete habit records?")).to_contain_text("saved mistakes")
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Delete records", exact=True)).to_be_focused()
    enter()
    expect(page.locator(".habits")).to_contain_text("3 more reviews")
    assert not (directory / mistakes.FILE).exists()
    assert not errors, errors
    print("Keyboard, axe and console OK", flush=True)


def recap(directory: Path) -> Room:
    room = Room(Config(seats=["human"] + ["random"]*3, seed=42), "12345678", 7)
    room.tokens = {"local": 0}
    v = room.game.state.public_view(0)
    legal = room.game.legal_actions()
    moves = [dict(**action_data(m, v), chance=c) for m, c in zip(legal[:2], [.19, .32])]
    item = dict(kind="opening", index=0, gap=.13, moves=moves, reason=coach.reason(v, legal[1]))
    room.reviews[0] = dict(status="done", compared=1, matched=0, items=[item], practice=True)
    pos = mistakes.position(v, legal, item)
    habits.record(directory, habits._digest("test-owner"), room, "local", room.reviews[0], [pos])
    step = history.Step(turn=0, current_player=0, phase="SETUP_SETTLEMENT", owners=[-1]*54,
                        buildings=[0]*54, roads=[-1]*72, robber=v.robber, visible_vp=[0]*4,
                        dice_roll=0, event="", chances=[.25]*4)
    replay = history.Replay(date="2026-12-20", seed=42, separate_red=True, player_trades=True,
                            seats=room.config.seats, colors=list(range(4)), winner=None,
                            scores=[0]*4, steps=[step, step.model_copy(update={"phase": "OVER"})])
    replay.save(directory, room.code)
    room.game.state.phase = Phase.OVER
    return room


def main() -> None:
    with TemporaryDirectory() as temp, patch.object(coach, "advisor",
                                                   return_value=SimpleNamespace(kind="heuristic")):
        directory = Path(temp)
        saves = directory / "saves"
        saves.mkdir()
        (saves / "12345678.json").touch()
        server = uvicorn.Server(uvicorn.Config(create_app(saves, games=directory), port=0,
                                               host="127.0.0.1", log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        load = patch.object(Room, "load", return_value=recap(directory))
        load.start()
        thread.start()
        try:
            deadline = monotonic() + 20
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(.04)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(args=["--renderer-process-limit=1"])
                port = server.servers[0].sockets[0].getsockname()[1]
                check(browser.new_page(reduced_motion="reduce"), directory, f"http://127.0.0.1:{port}")
        finally:
            server.should_exit = True
            thread.join(5)
            load.stop()


if __name__ == "__main__":
    main()

