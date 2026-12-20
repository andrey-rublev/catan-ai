"""Replay real games up to an offer and drive the production WebSocket client."""
import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest
from playwright.sync_api import expect, sync_playwright
import uvicorn

from catan.bots import HeuristicBot
from catan.engine import Phase, actions as A
from catan.server.app import DIST, create_app
from catan.server.room import Config, Room


def opening(directory: Path, seed: int = 0) -> Room:
    room = Room(Config(seats=["human", "heuristic"], seed=seed, delay_ms=50),
                f"ABCDEF0{seed}", seed)
    g = room.game
    bot = HeuristicBot()
    while not g.is_over:
        if seed == 0 and g.state.phase == Phase.MAIN:
            break
        move = bot.act(g, g.legal_actions())
        if seed == 1 and g.current_player == 1 and A.OFFER <= move < A.DECLINE:
            trial = g.clone()
            trial.step(move)
            if A.ACCEPT in trial.legal_actions() and g.state.turn > 6:
                # Leave the actual proposal to the running server.
                break
        room.advance(move)
    assert not g.is_over
    room.save(directory)
    return room


def test_original_save_keeps_legacy_rules(tmp_path: Path) -> None:
    room = opening(tmp_path)
    path = tmp_path / (room.code + ".json")
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["config"]["player_trades"]
    path.write_text(json.dumps(data), encoding="utf-8")
    restored = Room.load(path)
    assert not restored.game.state.player_trades
    assert restored.history == room.history
    assert not any(i >= A.OFFER for i in restored.game.legal_actions())


def test_websocket_trade_and_resume(tmp_path: Path) -> None:
    room = opening(tmp_path)
    url = "/api/games/" + room.code
    with TestClient(create_app(tmp_path)) as client, client.websocket_connect(url) as ws:
        ws.send_json({"token": next(iter(room.tokens))})
        state = ws.receive_json()
        offer = next(m for m in state["actions"] if (m["kind"], m["a"], m["b"]) == ("OFFER", 2, 3))
        ws.send_json({"action": offer["id"], "rev": state["rev"]})
        waiting = ws.receive_json()
        assert waiting["offer"] == offer and waiting["actions"] == []
        reply = ws.receive_json()
        assert reply["accepted"] == [1] and reply["offers_left"] == 2
        assert reply["resources"] == state["resources"]
        saved = Room.load(tmp_path / (room.code + ".json"))
        assert saved.game.state.pending_offer == offer["id"]
        assert saved.game.state.accepted == (1,)
        ws.send_json({"action": A.CONFIRM + 1, "rev": state["rev"]})
        assert "error" in ws.receive_json()
        ws.send_json({"action": A.CONFIRM + 1, "rev": reply["rev"]})
        final = ws.receive_json()
        assert final["offer"] is None and final["bank"] == state["bank"]
        assert final["trade_result"] == "CONFIRM"
        assert final["resources"] == [1, 0, 0, 2, 1]
        assert final["log"][-1] == [0, "traded 1 sheep for 1 wheat with seat 2"]


@pytest.mark.skipif(not (DIST / "index.html").exists(), reason="Build web first")
def test_trade_dialogs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rooms = [opening(tmp_path, seed) for seed in range(2)]
    local = DIST.parent / ".review" / "browsers"
    if local.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(local))
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path), host="127.0.0.1",
                                           port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 15
        while not server.started:
            assert thread.is_alive() and monotonic() < deadline
            sleep(0.02)
        site = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/"
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(has_touch=True)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(site)
            for room in rooms:
                page.evaluate("s => localStorage.setItem('game:' + s.id, JSON.stringify(s))",
                              dict(id=room.code, tokens=room.tokens, invites={}))

            def visit(room: Room) -> None:
                page.goto(site + "?" + room.code + "#" + room.code)

            def review(stage: str) -> None:
                for width, height in [(1440, 900), (768, 1024), (390, 844), (320, 640)]:
                    page.set_viewport_size({"width": width, "height": height})
                    dialog = page.get_by_role("dialog")
                    expect(dialog).to_be_visible()
                    assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth")
                    page.screenshot(path=tmp_path / f"{stage}-{width}.png")

            visit(rooms[0])
            page.get_by_role("button", name="Trade", exact=True).press("Enter")
            page.get_by_label("You give").select_option(label="1 Sheep")
            page.get_by_label("You get").select_option(label="1 Wheat")
            review("offer")
            page.get_by_role("button", name="Send offer").press("Enter")
            partner = page.get_by_role("button", name="Trade with AI Blue")
            expect(partner).to_be_visible()
            review("confirm")
            partner.tap()
            expect(page.get_by_role("dialog")).to_have_count(0)
            expect(page.get_by_role("status")).to_contain_text("Trade complete")
            page.screenshot(path=tmp_path / "result-320.png")
            page.get_by_role("button", name="Game log").tap()
            expect(page.get_by_role("dialog")).to_contain_text("traded 1 sheep for 1 wheat")
            visit(rooms[1])
            expect(page.get_by_role("dialog", name="Offer from AI Blue")).to_be_visible()
            review("answer")
            page.get_by_role("button", name="Accept").press("Enter")
            expect(page.get_by_role("dialog")).to_have_count(0)
            page.get_by_role("button", name="Game log").tap()
            expect(page.get_by_role("dialog")).to_contain_text("traded 1 sheep for 1 brick")
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
