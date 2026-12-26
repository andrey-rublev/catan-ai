"""Manual Chromium checks. Run from the repository root with the server package on PYTHONPATH."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import os

from playwright.sync_api import Page, expect, sync_playwright
import uvicorn

from catan.server import habits, history
from catan.server.app import DIST, create_app


def seed(directory: Path, owner: str, count: int) -> None:
    records = {}
    for i in range(count):
        losses = [("road", .16 if i < 10 else .06), ("bank_trade", .09 if i % 2 else .05)]
        if i % 2 == 0:
            losses.append(("discard", .09))
        if i >= 10:
            losses.append(("end_turn", .07))
        date = datetime(2026, 1, i+1, tzinfo=timezone.utc)
        records[f"{i:064x}"] = habits.Review(
            date=date, owner=owner, level="Medium", compared=30, matched=12,
            items=[habits.Lesson(kind=k, loss=v) for k, v in losses])
        scores = [10, 7] if i % 3 else [8, 10]
        final = history.Step(turn=30, current_player=0, phase="OVER", owners=[-1]*54,
                             buildings=[0]*54, roads=[-1]*72, robber=0, visible_vp=scores,
                             dice_roll=5, event="ended the turn")
        replay = history.Replay(date=date.isoformat(), seed=42, separate_red=True,
                                player_trades=True, seats=["human", "heuristic"],
                                colors=list(range(4)), scores=scores, winner=scores.index(10),
                                steps=[final.model_copy(update={"phase": "MAIN"}), final])
        replay.save(directory, f"{i:08X}")
    habits._write(directory / habits.FILE, records)


def check(page: Page, directory: Path, port: int) -> None:
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.set_default_timeout(6000)
    page.goto(f"http://127.0.0.1:{port}/")
    output = DIST.parent / ".review" / "habits"
    output.mkdir(exist_ok=True)
    axe = DIST.parent / "node_modules/axe-core/axe.min.js"
    if axe.exists():
        page.add_script_tag(path=axe)
    page.evaluate("document.fonts.ready")
    profile = page.get_by_role("button", name="Player profile")
    for count in (0, 2, 20):
        if count:
            cookie = next(c["value"] for c in page.context.cookies() if c["name"] == habits.COOKIE)
            seed(directory, habits._digest(cookie), count)
        for w, h in ((1440, 900), (768, 1024), (390, 844)):
            page.set_viewport_size({"width": w, "height": h})
            profile.press("Enter")
            expect(page.locator(".habits")).to_contain_text(
                {0: "3 more reviews", 2: "1 more review", 20: "Last 20"}[count])
            if count == 20:
                expect(page.locator(".habits li")).to_have_count(4)
                expect(page.locator(".habits li").first).to_contain_text("Improving")
                expect(page.locator(".habits li").last).to_contain_text("Getting worse")
                page.keyboard.press("Tab")
                page.keyboard.press("Tab")
                expect(page.locator(".habits li button").first).to_be_focused()
                page.locator(".habits").evaluate("el => el.scrollIntoView({block:'nearest'})")
            page.wait_for_timeout(120)
            assert page.evaluate("""[document.documentElement, document.querySelector('dialog')]
                .every(el => el.scrollWidth <= el.clientWidth)""")
            page.screenshot(path=output / f"{count}-{w}.jpg", quality=88)
            if axe.exists():
                issues = page.evaluate("""async () => (await axe.run(document, {
                    runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}
                })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
                assert not issues, (count, w, issues)
            print(count, w, "ok", flush=True)
            page.keyboard.press("Escape")
    profile.press("Enter")
    page.locator(".habits li button").nth(2).press("Enter")
    expect(page.get_by_role("dialog", name="How to play")).to_contain_text("Discarding on a seven")
    page.keyboard.press("Escape")
    expect(page.locator(".habits li button").nth(2)).to_be_focused()
    page.locator(".habits li button").first.press("Enter")
    expect(page.locator(".puzzle-step")).to_contain_text("Longest road")
    page.get_by_role("button", name="All puzzles").press("Enter")
    expect(page.get_by_role("heading", name="Practice a theme")).to_be_visible()
    page.get_by_role("button", name="Lobby").press("Enter")
    profile.press("Enter")
    page.locator(".habit-delete").press("Enter")
    cancel = page.get_by_role("button", name="Cancel", exact=True)
    expect(cancel).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(".habit-delete")).to_be_focused()
    page.keyboard.press("Enter")
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Delete records", exact=True)).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(".habits")).to_contain_text("3 more reviews")
    expect(page.locator("#habit-title")).to_be_focused()
    assert not (directory / habits.FILE).exists()
    assert not errors, errors
    print("keyboard, practice, deletion, console OK, axe", axe.exists())


def main() -> None:
    cache = DIST.parent / ".review/browsers"
    if cache.exists():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(cache)
    with TemporaryDirectory() as temp:
        server = uvicorn.Server(uvicorn.Config(create_app(games=Path(temp)), port=0,
                                               host="127.0.0.1", log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(.03)
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(reduced_motion="reduce")
                port = server.servers[0].sockets[0].getsockname()[1]
                check(page, Path(temp), port)
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()

