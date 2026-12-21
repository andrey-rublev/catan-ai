"""Exercise the actual Windows app with Playwright. Requires a free port 8000."""
from contextlib import contextmanager
from collections.abc import Iterator
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.request import urlopen

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "dist/Tidehold/Tidehold.exe"
URL = "http://127.0.0.1:8000/"


@contextmanager
def running() -> Iterator[None]:
    with socket.socket() as check:
        check.bind(("127.0.0.1", 8000))
    with TemporaryDirectory() as home:
        env = dict(os.environ, LOCALAPPDATA=home)
        env.pop("TIDEHOLD_SAVES", None)
        start = perf_counter()
        with subprocess.Popen([EXE, "--no-browser"], env=env, cwd=home) as process:
            try:
                while process.poll() is None and perf_counter() - start < 45:
                    try:
                        with urlopen(URL, timeout=.2) as response:
                            assert b"Tidehold" in response.read()
                        break
                    except OSError:
                        sleep(.02)
                else:
                    raise RuntimeError("Tidehold failed to start")
                print(f"Process launch to HTTP response: {perf_counter() - start:.2f} s", flush=True)
                yield
            finally:
                process.terminate()


def capture(page: Page, state: str) -> None:
    for width, height in ((1440, 900), (768, 1024), (390, 844)):
        page.set_viewport_size(dict(width=width, height=height))
        page.evaluate("document.fonts.ready")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        dialog = state == "players" and page.get_by_role("button", name="Players").is_visible()
        if dialog:
            page.get_by_role("button", name="Players").press("Enter")
            expect(page.get_by_role("dialog")).to_contain_text("Portable")
        page.screenshot(path=ROOT / f"docs/img/portable_app/{state}-{width}.jpg",
                        quality=88, full_page=True)
        if dialog:
            page.keyboard.press("Escape")


def main() -> None:
    cache = ROOT / "web/.review/browsers"
    if cache.exists():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        with running():
            page.goto(URL)
            page.wait_for_function("!!navigator.serviceWorker.controller")
            session = page.context.new_cdp_session(page)
            assert not session.send("Page.getAppManifest")["errors"]
            assert not session.send("Page.getInstallabilityErrors")["installabilityErrors"]
            page.get_by_label("Board seed").fill("1729")
            page.get_by_label("Seat 2 player").select_option("neural")
            expect(page.locator(".setup svg").first).to_be_visible()
            capture(page, "lobby")
            page.get_by_role("button", name="Start game").press("Enter")
            expect(page.locator(".roster")).to_contain_text("Portable")
            capture(page, "players")
            for kind in ("settlement", "road"):
                page.locator(f'.target[aria-label^="Build {kind}"]').first.press("Enter")
            page.locator(".piece").nth(3).wait_for()
            expect(page.locator(".roster")).to_contain_text("Portable")
            page.goto(URL)
            page.get_by_label("Board seed").wait_for()
        assert page.reload().from_service_worker
        expect(page.get_by_role("heading")).to_have_text("The table is offline")
        capture(page, "offline")
        with running():
            page.keyboard.press("Tab")
            expect(page.get_by_role("link", name="Try again")).to_be_focused()
            page.keyboard.press("Enter")
            page.get_by_label("Board seed").wait_for()
        assert not errors, errors
        browser.close()
        print("Portable play and offline recovery passed with no console errors.")


if __name__ == "__main__":
    main()
