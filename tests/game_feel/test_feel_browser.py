"""Drive a real spectator socket and the built app, including a saved midgame."""
from collections.abc import Iterator
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest
import uvicorn
from playwright.sync_api import Error, Page, expect, sync_playwright

from catan.server.app import DIST, create_app
from catan.server.room import Config, Room


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Page]:
    if not (DIST / "index.html").exists():
        pytest.skip("Build web first")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    saves = tmp_path / "saves"
    saves.mkdir()
    sessions = []
    review = request.node.name == "test_review"
    start_move = 440 if request.node.originalname == "test_bot_recap" else 16
    for i in range(3 if review else 1):
        room = Room(Config(seed=1729, seats=["army", "port", "road", "city"], delay_ms=0),
                    f"FEE1{i:04d}", 42)
        for _ in range(start_move):
            if room.game.is_over:
                break
            room.advance(room.policies[room.game.current_player].choose(room.game))
        room.save(saves)
        sessions.append(dict(id=room.code, tokens=room.tokens, invites={}))
    server = uvicorn.Server(uvicorn.Config(create_app(saves, games=tmp_path / "archive"),
                                           host="127.0.0.1", port=0, log_level="error"))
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
            tab = browser.new_page(reduced_motion="reduce")
            errors = []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            tab.goto(f"http://127.0.0.1:{port}/")
            tab.evaluate("""sessions => sessions.forEach(s =>
                localStorage.setItem('game:'+s.id, JSON.stringify(s)))""", sessions)
            yield tab
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)


def test_motion_change_during_turn(page: Page) -> None:
    """A full roll already uses more than Quick's entire turn budget."""
    page.emulate_media(reduced_motion="no-preference")
    page.goto(page.url + "#FEE10000")
    page.reload()
    step = page.get_by_role("button", name="Step", exact=True)
    step.press("Enter")
    expect(page.get_by_role("img", name="Last roll 9")).to_be_visible()
    expect(step).to_be_focused()
    page.get_by_role("button", name="Settings").press("Enter")
    page.get_by_label("Animations").select_option("quick")
    page.keyboard.press("Escape")
    expect(page.locator(".flight")).to_have_count(0)
    step.press("Enter")
    expect(page.locator("[data-road].piece")).to_have_count(9)
    expect(step).to_be_focused()
    # The next turn has a fresh budget and can animate again.
    step.press("Enter")
    expect(page.get_by_role("status")).to_contain_text("Turn 2")
    page.evaluate("""() => {
        window.rolls = 0
        const animate = Element.prototype.animate
        Element.prototype.animate = function(...args) {
            if (this.matches('.dice span')) window.rolls++
            return animate.apply(this, args)
        }
    }""")
    step.press("Enter")
    expect(page.get_by_role("img", name="Last roll 2")).to_be_visible()
    assert page.evaluate("window.rolls") == 2


@pytest.mark.parametrize("speed", ["off", "quick"])
def test_bot_recap(page: Page, speed: str) -> None:
    def press(name: str) -> None:
        page.get_by_role("button", name=name, exact=True).press("Enter")

    press("Settings")
    motion = page.get_by_label("Animations")
    expect(motion).to_have_value("off")
    expect(page.get_by_role("switch", name="Sound effects")).not_to_be_checked()
    page.get_by_role("switch", name="Sound effects").press("Space")
    page.get_by_label("Volume").press("Home")
    page.get_by_label("Volume").press("ArrowRight")
    motion.select_option("full")
    motion.select_option(speed)
    page.reload()
    press("Settings")
    expect(motion).to_have_value(speed)
    expect(page.get_by_label("Volume")).to_have_value("1")
    expect(page.get_by_role("switch", name="Sound effects")).to_be_checked()
    press("Close")
    page.goto(page.url + "#FEE10000")
    page.add_init_script("""(() => {
      window.contexts = 0
      window.AudioContext = class extends AudioContext {
        constructor(...args) {
          super(...args)
          window.contexts++
        }
      }
      window.animated = 0
      window.notes = 0
      const oscillator = AudioContext.prototype.createOscillator
      AudioContext.prototype.createOscillator = function() {
        window.notes++
        return oscillator.call(this)
      }
      const animate = Element.prototype.animate
      Element.prototype.animate = function(...args) {
        window.animated++
        return animate.apply(this,args)
      }
    })()""")
    page.reload()
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible()
    assert page.evaluate("window.contexts") == 0
    press("Play")
    dialog = page.get_by_role("dialog", name="Game recap")
    expect(dialog).to_be_visible(timeout=45000)
    expect(dialog.locator(".histogram li")).to_have_count(11, timeout=10000)
    assert page.evaluate("window.animated > 0") == (speed == "quick")
    assert page.evaluate("window.notes > 0")
    assert dialog.evaluate("d => d.contains(document.activeElement)")
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    expect(page.get_by_role("button", name="View game recap")).to_be_focused()
    press("View game recap")
    dialog.locator(".chart .moment").first.press("Enter")
    expect(page.get_by_label("Replay move")).to_be_visible()


@pytest.mark.skipif(not os.getenv("GAME_FEEL_REVIEW"), reason="Set GAME_FEEL_REVIEW to capture screens")
def test_review(page: Page) -> None:
    output = DIST.parents[1] / "docs" / "img" / "game_feel"
    output.mkdir(exist_ok=True, parents=True)
    page.emulate_media(reduced_motion="no-preference")
    sizes = [(1440, 900), (768, 1024), (390, 844)]
    url = page.url
    page.set_viewport_size(dict(width=390, height=844))
    page.get_by_role("button", name="Settings").click()
    expect(page.get_by_label("Animations")).to_have_value("full")
    page.evaluate("document.fonts.ready")
    page.screenshot(path=output / "settings-390.jpg", quality=90)
    page.keyboard.press("Escape")
    for i, (width, height) in enumerate(sizes):
        page.set_viewport_size(dict(width=width, height=height))
        page.goto(url + f"#FEE1{i:04d}")
        page.reload()
        page.evaluate("document.fonts.ready")
        page.evaluate("""() => {
          const animate = Element.prototype.animate
          Element.prototype.animate = function(frames,options) {
            const a = animate.call(this,frames,options)
            // Freeze the complete 700 ms production sequence on a single frame.
            a.pause()
            a.currentTime = 480
            return a
          }
        }""")
        page.get_by_role("button", name="Step", exact=True).press("Enter")
        expect(page.locator(".flight")).to_have_count(3)
        page.screenshot(path=output / f"production-{width}.jpg", quality=90)
    page.reload()
    page.get_by_role("button", name="Play", exact=True).press("Enter")
    page.locator(".histogram").wait_for(timeout=75000)
    page.wait_for_function("!document.body.innerText.includes('Calculating win chances')", timeout=60000)
    for width, height in sizes:
        page.set_viewport_size(dict(width=width, height=height))
        page.evaluate("document.querySelector('dialog').scrollTop=0")
        page.wait_for_timeout(200)
        assert page.evaluate("""() => {
            const d = document.querySelector('dialog')
            return d.scrollWidth <= d.clientWidth && document.documentElement.scrollWidth <= innerWidth
        }""")
        page.screenshot(path=output / f"recap-{width}.jpg", quality=90)
        axe = DIST.parent / ".review" / "play-axe.js"
        if axe.exists():
            if not page.evaluate("!!window.axe"):
                page.add_script_tag(path=axe)
            issues = page.evaluate("""async () => (await axe.run(document, {
                runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}
            })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
            assert not issues, (width, issues)
        if width == 390:
            page.evaluate("document.querySelector('dialog').scrollTop=2000")
            page.screenshot(path=output / "recap-analysis-390.jpg", quality=90)
