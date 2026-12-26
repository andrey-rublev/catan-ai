"""Offline browser harness. Only the test replaces the fixed invitation origin."""
import json
import socket
import time
from pathlib import Path
from threading import Thread

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse

from catan.bridge import colonist, runtime, screens
from catan.server.app import create_app, DIST

pw = pytest.importorskip("playwright.sync_api")
msgpack = pytest.importorskip("msgpack")

PAGE = """
<div id="scene_room_container">
  <div id="room_center_rules_settings"><span class="item-scroll-cell selected">Private Game</span></div>
  <div id="room_center_link">https://colonist.io/#ABCD</div>
  <input type="checkbox" id="room_center_checkbox_ready">
</div>
<button aria-label="Decline trade" hidden>Decline trade</button>
<script>
const socket = new WebSocket("ws://"+location.host+"/frames")
socket.onmessage = () => {document.querySelector('button').hidden=false}
document.querySelector('input').onchange = () => {
  document.querySelector('#scene_room_container').hidden=true
  socket.send('ready')
}
document.querySelector('button').onclick = e => {
  e.target.hidden=true
  socket.send('decline')
}
window.socketGameSend = {
  confirmBuildSettlement(i){socket.send('settlement '+i)},
  confirmBuildRoad(i){socket.send('road '+i)}
}
</script>
"""


def harness(actions: list[str]) -> FastAPI:
    api = FastAPI()

    @api.get("/fake")
    def table() -> HTMLResponse:
        return HTMLResponse(PAGE)

    @api.websocket("/frames")
    async def replay(ws: WebSocket) -> None:
        await ws.accept()
        recording = json.loads((Path(__file__).parent / "fixtures/opening.json").read_text())
        if await ws.receive_text() != "ready":
            return
        frame = recording["snapshot"]
        frame["gameState"]["tradeState"]["activeOffers"]["one"] = {"creator": 2}
        await ws.send_bytes(msgpack.packb(dict(data=dict(type=4, payload=frame))))
        for diff in recording["diffs"][:2]:
            command = await ws.receive_text()
            actions.append(command)
            if command == "decline":
                command = await ws.receive_text()
                actions.append(command)
            action, index = command.split()
            field = "tileCornerStates" if action == "settlement" else "tileEdgeStates"
            diff["mapState"][field] = {index: next(iter(diff["mapState"][field].values()))}
            await ws.send_json(dict(data=dict(type=91, payload=dict(diff=diff))))
        await ws.receive()

    api.mount("/", create_app())
    return api


def test_browser_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    local = screens.ROOT / "runs/bridge/browsers"
    if local.exists():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(local))
    original = pw.BrowserType.launch_persistent_context

    def headless(browser, profile, **options):
        options.update(headless=True, no_viewport=False, channel="chromium")
        return original(browser, profile, **options)

    monkeypatch.setattr(pw.BrowserType, "launch_persistent_context", headless)
    monkeypatch.setattr(runtime, "DATA", tmp_path)
    monkeypatch.setattr(screens, "detect", lambda: dict(wsl=True, ubuntu=True, ready=True, error=""))
    actions: list[str] = []
    with socket.socket() as sock, pw.sync_playwright() as app:
        if not Path(app.chromium.executable_path).exists():
            pytest.skip("Install Playwright Chromium for the offline loop")
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(harness(actions), log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        base = "http://127.0.0.1:" + str(sock.getsockname()[1])
        monkeypatch.setattr(colonist, "SITE", base + "/fake")
        monkeypatch.setattr(colonist, "ENDPOINT", "127.0.0.1")
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            browser = app.chromium.launch(channel="chromium")
            panel = browser.new_page()
            errors = []
            panel.on("pageerror", lambda e: errors.append(str(e)))
            panel.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            api = app.request.new_context(base_url=base, extra_http_headers={"x-tidehold": "bridge"})
            panel.set_default_timeout(60000)  # the browser starts slowly while matches fill the processor
            if (DIST / "index.html").exists():
                panel.goto(base + "/bridge")
                panel.get_by_label("Display name").fill("Mariner")
                panel.get_by_label("Room link or code").fill("ABCD")
                panel.get_by_label("Think delay (s)").fill("0.2")
                panel.get_by_label("Where it plays").select_option("0")
                panel.get_by_label("Approve each move").check()
                panel.get_by_role("checkbox").check()
                panel.get_by_text("Start player").click()
                panel.get_by_text("Approve move").wait_for()
                for width in (1440, 390):
                    panel.set_viewport_size(dict(width=width, height=900))
                    panel.screenshot(path=tmp_path / f"approve-{width}.png", full_page=True)
                    assert panel.locator("article [aria-live]").evaluate(
                        "e => e.closest('article').contains(e) && getComputedStyle(e).position !== 'fixed'")
                panel.get_by_text("Pause", exact=True).click()
                panel.get_by_text("Resume", exact=True).wait_for()
                assert actions == ["decline"]
                panel.get_by_text("Resume", exact=True).click()
                panel.get_by_text("Approve move").click()
                panel.get_by_text("Confirmed · Build settlement", exact=False).wait_for()
                panel.get_by_text("Switch to auto").click()
                panel.get_by_text("Waiting", exact=True).wait_for()
                for width in (1440, 768, 390):
                    panel.set_viewport_size(dict(width=width, height=900))
                    assert panel.evaluate("document.documentElement.scrollWidth") <= width
                    panel.screenshot(path=tmp_path / f"active-{width}.png", full_page=True)
                panel.get_by_text("Stop", exact=True).click()
                panel.get_by_text("Stopped", exact=True).wait_for()
                assert not errors
            else:
                result = api.post("/api/bridge", data=dict(name="Mariner", room="ABCD", private=True, delay=.1))
                assert result.ok
                for _ in range(100):
                    if len(actions) == 3:
                        break
                    time.sleep(.1)
                api.post("/api/bridge/" + result.json()["id"] + "/stop")
            assert [a.split()[0] for a in actions] == ["decline", "settlement", "road"]
            player = api.get("/api/bridge").json()[0]
            assert player["model"] == "Medium" and player["warning"]
            browser.close()
        finally:
            server.should_exit = True
            thread.join(15)
