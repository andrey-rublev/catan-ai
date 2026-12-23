"""Private recap ownership, paired validation and background lifetime."""
import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.server import coach, game_review as review, history
from catan.server.app import create_app
from catan.server.policies import Policy
from catan.server.room import Config, Room


def finished() -> Room:
    room = Room(Config(seats=["human"] * 4, remote=[3], seed=1729), "ABCD0001", 42)
    bot = Policy("heuristic", None, trades=True)
    while not room.game.is_over:
        room.advance(bot.choose(room.game))
    return room


def test_private_review_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    room = finished()
    games = tmp_path / "public"
    room.tokens.update(remote=3, spectator=None)
    room.save(tmp_path)
    archive, _ = history.capture(room)
    archive.save(games, room.code)

    def marked(source: Room, seat: int):
        assert all(v.player == seat for _, v, _, _ in review.decisions(source, seat))
        yield dict(status="done", private_marker=seat)

    monkeypatch.setattr(review, "review", marked)
    with TestClient(create_app(tmp_path, games=games)) as client:
        for token, seat in [*room.tokens.items(), ("unknown", None)]:
            with client.websocket_connect(f"/api/games/{room.code}/review") as ws:
                ws.send_text(token)
                if seat in (None, 3):
                    assert ws.receive()["code"] == 4403
                else:
                    assert ws.receive_json() == dict(status="done", private_marker=seat)
            if token in room.tokens:
                with client.websocket_connect(f"/api/games/{room.code}") as ws:
                    ws.send_json(dict(token=token))
                    assert "private_marker" not in str(ws.receive_json())
        for suffix in ("", "/export"):
            response = client.get("/api/history/" + room.code + suffix)
            assert response.status_code == 200
            assert "private_marker" not in response.text
        assert client.get("/api/history/" + room.code + "/export").json() == archive.model_dump(mode="json")


def test_review_seed_and_hidden_hands() -> None:
    policy = coach.advisor(4, True)
    if policy.kind != "neural":
        pytest.skip("Hard checkpoint unavailable")
    room = finished()
    game = history.initial_game(room)
    opening = review.decisions(room, 0)[0]
    for i, move in enumerate(room.history):
        hands = game.state.resources
        if game.current_player == 0 and len(game.legal_actions()) > 1:
            pair = next(((a, b) for a in range(5) for b in range(5)
                         if a != b and hands[1][a] and hands[2][b]), None)
            if pair:
                def run() -> list[dict]:
                    choice = (i, game.state.public_view(0), game.legal_actions(), move)
                    return list(review.analyze(policy, [opening, choice], 91))

                expected = run()
                assert expected[-1]["compared"] == 2 and run() == expected
                a, b = pair
                for hand, sign in [(hands[1], 1), (hands[2], -1)]:
                    hand[a] -= sign
                    hand[b] += sign
                assert run() == expected
                return
        game.step(move)
    pytest.fail("no hidden swap")


def test_review_noise_and_fresh_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    choices = review.decisions(finished(), 0)
    policy = Policy("heuristic", None)
    monkeypatch.setattr(coach, "shortlist", lambda p, v, legal: legal[:2])
    noisy = True

    def paired(p, view, moves, rng, samples):
        if samples == 2:
            return np.tile([.1, .9] + [.3] * (len(moves)-2), (samples, 1))
        assert len(moves) == 2 and samples == 20
        return np.tile([[.4, 1.], [.4, 0.]] if noisy else [[.4, .5], [.4, .5]], (10, 1))

    monkeypatch.setattr(coach, "paired", paired)
    frames = list(review.analyze(policy, choices))
    assert frames[-1]["items"] == []
    assert frames[-1]["matched"] == sum(legal[0] == move for _, _, legal, move in choices)
    assert sum(f["status"] == "verify" for f in frames) == 8
    noisy = False
    items = list(review.analyze(policy, choices))[-1]["items"]
    assert len(items) == 5
    assert [move["chance"] for move in items[0]["moves"]] == pytest.approx([.4, .5])


def test_review_medium_and_disconnect() -> None:
    room = finished()
    room.config.checkpoint = "missing.pt"
    assert list(review.review(room, 0)) == [{"status": "medium"}]
    room.thinking = True

    class Socket:
        async def accept(self):
            pass

        async def receive_text(self):
            return next(iter(room.tokens))

        async def receive(self):
            await asyncio.sleep(.01)
            return {"type": "websocket.disconnect"}

        async def send_json(self, frame):
            pytest.fail("sent after disconnect")

    async def run():
        await review.serve(Socket(), room, {room.code: room})
        room.thinking = False
        await asyncio.sleep(.06)
        assert not room.reviews and len(asyncio.all_tasks()) == 1

    asyncio.run(run())


def test_review_hotseat_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from threading import Thread
    from time import monotonic, sleep
    import uvicorn
    from catan.server.app import DIST

    pw = pytest.importorskip("playwright.sync_api")
    if not (DIST / "index.html").is_file():
        pytest.skip("build web first")
    cache = DIST.parent / ".review" / "browsers"
    if cache.exists():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    room = finished()
    room.save(tmp_path)
    archive, _ = history.capture(room)
    archive.steps[0].chances = [.25] * 4
    games = tmp_path / "public"
    archive.save(games, room.code)
    seen = []

    def record(source: Room, seat: int):
        seen.append(seat)
        yield dict(status="done", compared=4, matched=seat, items=[])

    monkeypatch.setattr(review, "review", record)
    app = create_app(tmp_path, games=games)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    with pw.sync_playwright() as driver:
        try:
            browser = driver.chromium.launch()
        except pw.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("install Chromium")
            raise
        thread.start()
        try:
            deadline = monotonic()+10
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline
                sleep(.02)
            page = browser.new_page(viewport=dict(width=390, height=844))
            page.set_default_timeout(4000)
            session = json.dumps(dict(id=room.code, tokens=room.tokens, invites={}))
            page.add_init_script(f"localStorage.setItem('game:{room.code}', JSON.stringify({session}))")
            port = server.servers[0].sockets[0].getsockname()[1]
            page.goto(f"http://127.0.0.1:{port}/#{room.code}")
            for seat, name in enumerate(["Coral", "Blue"]):
                page.get_by_role("button", name=f"Review as {name}").press("Enter")
                page.get_by_text("Pass to " + name).wait_for()
                assert len(seen) == seat and page.locator(".decisions").count() == 0
                page.get_by_text("Show my review").press("Enter")
                page.get_by_text("No clear mistakes were found.").wait_for()
                assert seen == list(range(seat+1))
                page.keyboard.press("Escape")
                page.locator(".decisions").wait_for(state="detached")
        finally:
            browser.close()
            server.should_exit = True
            thread.join(5)
