"""Keyboard and accessibility checks against the built app and real socket playback."""
from collections.abc import Iterator
import os
import re
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest
from playwright.sync_api import Error, Page, expect, sync_playwright
import uvicorn

from catan.server.app import DIST, create_app
from catan.server.room import Config, Room


def test_public_narration_data() -> None:
    room = Room(Config(seed=1729, seats=["army", "port", "road", "city"]), "A1234567", 42)
    seen = set()
    while not room.game.is_over:
        prev = room.message(None)
        actor = prev["current_player"]
        room.advance(room.policies[actor].choose(room.game))
        frame = room.message(None)
        assert frame["log"][-1][0] == actor
        for index, event in enumerate(frame["events"]):
            kind = event["kind"]
            seen.add(kind)
            if kind == "production":
                first = frame["events"][0]
                assert index > 0 and (first["kind"] == "dice" or prev["phase"] == "SETUP_SETTLEMENT" and first["piece"] == "settlement")
                assert event["count"] > 0 and event["resource"] in range(5)
                assert event["player"] in range(4)
            elif kind == "trade":
                assert len(event["give"]) == len(event["take"]) == 2
                assert "partner" in event
            elif kind == "robber":
                assert frame["robber"] == event["tile"]
            elif kind == "steal":
                assert event["source"] != event["player"] and "resource" not in event
            elif kind in ("buy", "discard"):
                assert event == dict(kind=kind, player=actor)  # The card stays hidden.
            elif kind == "play":
                assert event["player"] == actor and event["card"] in range(4)
            elif kind == "build":
                assert event["player"] == actor and event["site"] >= 0
        for award in ("largest_army", "longest_road"):
            if frame[award] != prev[award]:
                seen.add(award)
    assert seen == {"production", "trade", "robber", "steal", "build", "dice", "buy", "discard", "play", "gain",
                    "largest_army", "longest_road"}
    assert frame["scores"][frame["winner"]] >= 10


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Page]:
    if not (DIST / "index.html").is_file():
        pytest.skip("Build web first")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    saves = tmp_path / "saves"
    saves.mkdir()
    human = Room(Config(seed=1729, seats=["human", "random"], delay_ms=150,
                        player_trades=False), "ACCE5501", 42)
    rooms = [human]
    if request.node.originalname == "test_axe":
        trade = Room(Config(seed=1729, seats=["human", "army", "port", "city"]), "ACCE5502", 42)
        # Use an inland site for the second grant so trading is available.
        for i in range(17):
            p = trade.game.current_player
            if p:
                move = trade.policies[p].choose(trade.game)
            else:
                move = trade.game.legal_actions()[8 if i == 14 else 0]
            trade.advance(move)
        bots = Room(Config(seed=1729, seats=["army", "port", "road", "city"], delay_ms=0),
                    "ACCE5503", 42)
        for _ in range(440):
            if bots.game.is_over:
                break
            bots.advance(bots.policies[bots.game.current_player].choose(bots.game))
        rooms.extend([trade, bots])
    sessions = []
    for room in rooms:
        room.save(saves)
        sessions.append(dict(id=room.code, tokens=room.tokens, invites={}))
    app = create_app(saves, games=tmp_path / "archive")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 20
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(.03)
        port = server.servers[0].sockets[0].getsockname()[1]
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    pytest.skip("Install Playwright Chromium")
                raise
            tab = browser.new_page(reduced_motion="reduce", has_touch=True)
            tab.set_default_timeout(7000)
            errors = []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            tab.goto(f"http://127.0.0.1:{port}/")
            tab.evaluate("""games => games.forEach(s =>
                localStorage.setItem('game:'+s.id, JSON.stringify(s)))""", sessions)
            yield tab
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)


def enter(page: Page, number: int) -> None:
    page.goto(page.url.split("#")[0] + f"#ACCE550{number}")
    page.reload()
    page.locator(".turn").wait_for()


def test_keyboard(page: Page) -> None:
    page.get_by_label("Board seed").press("?")
    expect(page.locator("dialog")).to_have_count(0)
    enter(page, 1)
    key = page.keyboard.press
    target = page.locator('.target[tabindex="0"]')
    expect(target).to_be_focused()
    key("?")
    expect(page.get_by_role("dialog", name="Keyboard shortcuts")).to_be_visible()
    key("Escape")
    expect(target).to_be_focused()
    for _ in range(2):
        expect(target).to_have_attribute("aria-label", re.compile("Build settlement at site .+, "))
        expect(target).to_be_focused()
        first = target.get_attribute("aria-label")
        key("ArrowRight")
        if first == target.get_attribute("aria-label"):
            key("ArrowLeft")
        assert first != target.get_attribute("aria-label")
        expect(target).to_be_focused()
        key("Enter")
        expect(target).to_have_attribute("aria-label", re.compile("Build road"))
        expect(target).to_be_focused()
        key("Space")
    roll = page.get_by_role("button", name="Roll dice")
    expect(roll).to_be_focused()
    key("Enter")
    expect(page.locator(".announcer").first).to_contain_text("rolled")
    page.wait_for_selector(".target, .hand .primary:enabled")
    if target.count():
        key("Enter")
        page.wait_for_selector("dialog .secondary, .hand .primary:enabled")
        if page.locator("dialog").count():
            key("Tab")
            key("Enter")
    end = page.get_by_role("button", name="End turn")
    expect(end).to_be_focused()
    key("Enter")
    expect(page.locator(".turn")).to_contain_text("Thinking")
    expect(page.locator("body")).not_to_be_focused()
    expect(roll).to_be_focused()
    summary = page.locator(".announcer").first.locator("p").last
    expect(summary).to_contain_text("AI Blue rolled")
    expect(summary).to_contain_text("Your turn")


def test_preferences(page: Page) -> None:
    settings = page.get_by_role("button", name="Settings")
    settings.click()
    page.get_by_label("Colour vision").select_option("safe")
    page.get_by_label("Text size").select_option("130")
    page.get_by_role("switch", name="High contrast").click()
    page.reload()
    settings.click()
    expect(page.get_by_label("Colour vision")).to_have_value("safe")
    expect(page.get_by_label("Text size")).to_have_value("130")
    expect(page.get_by_role("switch", name="High contrast")).to_be_checked()
    expect(page.locator(".terrain-key").first).to_be_visible()
    for size in ("115", "100"):
        page.get_by_label("Text size").select_option(size)
        page.reload()
        settings.click()
        expect(page.get_by_label("Text size")).to_have_value(size)


def bounds(page: Page) -> None:
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("Array.from(document.querySelectorAll('dialog')).every(d => d.scrollWidth <= d.clientWidth)")
    if page.viewport_size["width"] <= 390:
        assert not page.evaluate("""() => Array.from(document.querySelectorAll('button'))
            .filter(b => b.offsetWidth && (b.offsetHeight < 44 || b.offsetWidth < 44))
            .map(b => b.outerHTML.slice(0,120))""")


def review(page: Page, name: str) -> None:
    capture = os.getenv("ACCESS_MOBILE_REVIEW")
    sizes = [(1440, 900), (768, 1024), (390, 844), (360, 740)]
    page.evaluate("document.fonts.ready")
    for width, height in sizes:
        page.set_viewport_size(dict(width=width, height=height))
        bounds(page)
        if capture:
            out = DIST.parents[1] / "docs" / "img" / "access_mobile"
            out.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=out / f"{name}-{width}.jpg", quality=90, full_page=name.startswith("lobby"))
        if not page.evaluate("!!window.axe"):
            page.add_script_tag(path=DIST.parent / "node_modules/axe-core/axe.min.js")
        issues = page.evaluate("""async () => (await axe.run(document)).violations
          .filter(v => ['serious','critical'].includes(v.impact) || v.id === 'color-contrast')
          .map(v => [v.id, v.nodes[0].target, v.nodes[0].failureSummary])""")
        assert not issues, (name, width, issues)


@pytest.mark.parametrize("contrast", [False, True])
def test_axe(page: Page, contrast: bool) -> None:
    if not (DIST.parent / "node_modules/axe-core/axe.min.js").exists():
        pytest.skip("Install web development dependencies for axe")
    if contrast:
        page.evaluate("""localStorage.setItem('tidehold:settings',JSON.stringify({
            palette:true, contrast:true, textSize:130}))""")
        page.reload()
    suffix = "-contrast" if contrast else ""
    page.locator(".island").wait_for()
    review(page, "lobby" + suffix)
    enter(page, 2)
    review(page, "game" + suffix)
    page.get_by_role("button", name="Trade", exact=True).click()
    page.get_by_role("dialog", name="Trade").wait_for()
    review(page, "trade" + suffix)
    page.keyboard.press("Escape")
    enter(page, 3)
    page.get_by_role("button", name="Play", exact=True).press("Enter")
    page.locator(".histogram").wait_for(timeout=45000)
    expect(page.locator("dialog .announcer")).to_contain_text("won with")
    if os.getenv("ACCESS_MOBILE_REVIEW"):
        page.wait_for_function("!document.body.innerText.includes('Calculating win chances')",
                               timeout=60000)
    graph = page.get_by_label("Inspect move")
    expect(graph).to_have_attribute("aria-valuetext", re.compile(r"Move .*Coral .*Blue .*Gold .*Violet "))
    review(page, "recap" + suffix)
    graph.press("Home")
    expect(graph).to_have_attribute("aria-valuetext", re.compile("Move 0,"))
    expect(graph).to_be_focused()


@pytest.mark.parametrize("width,height", [(390, 844), (360, 740)])
def test_phone(page: Page, width: int, height: int) -> None:
    page.set_viewport_size(dict(width=width, height=height))
    enter(page, 1)
    bounds(page)
    bar = page.locator(".hand")
    expect(bar).to_be_in_viewport(ratio=1)
    assert bar.evaluate("b => b.getBoundingClientRect().bottom === innerHeight")
    board = page.locator(".island")
    expect(board).to_be_in_viewport(ratio=1)
    if os.getenv("ACCESS_MOBILE_REVIEW"):
        page.screenshot(path=DIST.parents[1] / f"docs/img/access_mobile/opening-{width}.jpg", quality=90)
    cdp = page.context.new_cdp_session(page)
    box = board.bounding_box()

    def touch(kind: str, *xs: int) -> None:
        cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [
            {"x": x, "y": box["y"] + box["height"] / 2, "id": i} for i, x in enumerate(xs)]})

    original = board.get_attribute("viewBox")
    touch("touchStart", 140, 200)
    touch("touchMove", 90, 250)
    touch("touchEnd")
    expect(board).not_to_have_attribute("viewBox", original)
    zoomed = board.get_attribute("viewBox")
    touch("touchStart", 150)
    touch("touchMove", 195)
    touch("touchEnd")
    expect(board).not_to_have_attribute("viewBox", zoomed)
    page.get_by_text("Fit board").tap()
    expect(board).to_have_attribute("viewBox", original)
    page.locator(".place").tap()
    expect(page.locator(".place")).to_contain_text("Build road")
    page.get_by_role("button", name="My hand").tap()
    expect(page.get_by_role("dialog")).to_be_visible()
    bounds(page)
    if os.getenv("ACCESS_MOBILE_REVIEW"):
        page.screenshot(path=DIST.parents[1] / f"docs/img/access_mobile/hand-{width}.jpg", quality=90)
    page.keyboard.press("Escape")
    page.get_by_label("Coach mode").tap()
    page.locator(".pick").first.wait_for(timeout=30000)
    expect(page.locator(".advice-sheet")).to_be_in_viewport(ratio=1)
    bounds(page)
    if os.getenv("ACCESS_MOBILE_REVIEW"):
        page.screenshot(path=DIST.parents[1] / f"docs/img/access_mobile/coach-{width}.jpg", quality=90)
    assert page.locator(".quick").evaluate("""nav =>
        nav.getBoundingClientRect().bottom <= document.querySelector('.advice-sheet').getBoundingClientRect().top""")
    page.get_by_label("Close coach").tap()
    expect(page.locator(".pick")).to_have_count(0)
