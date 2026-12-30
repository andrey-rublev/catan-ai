"""A person without the cards for an offer is not asked: the room declines for them and nothing else.
In the page, questions about a move wait until the move has been shown."""
import asyncio
from collections.abc import Iterator
import json
from pathlib import Path
from threading import Thread
from time import sleep

from fastapi import WebSocket
from playwright.sync_api import Error, Page, expect, sync_playwright
import pytest
import uvicorn

from catan.engine import actions as A
from catan.server.app import DIST, create_app
from catan.server.room import Config, Room


class Client(WebSocket):
    def __init__(self) -> None:
        self.frames: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.frames.append(data)


def offered(held: tuple[int, ...], humans: int = 1) -> Room:
    """Seat 3 offers 1 wood for 1 ore, and seat 0, with these cards, answers first."""
    seats = ["human"] * humans + ["random"] * (4 - humans)
    room = Room(Config(seats=seats, seed=7, delay_ms=0), "7A000000", 7)
    while room.game.state.turn < 20 or room.game.current_player != 3 or room.game.state.phase.name != "MAIN":
        legal = [i for i in room.game.legal_actions() if i < A.OFFER]
        room.advance(legal[-1])
    state = room.game.state
    for seat, hand in ((3, (1, 0, 0, 0, 0)), (0, held)):
        for r, n in enumerate(hand):
            state.bank[r] += state.resources[seat][r] - n
            state.resources[seat][r] = n
    room.advance(next(i for i in room.game.legal_actions() if i >= A.OFFER and A.decode(i)[1:] == (0, 4)))
    assert room.game.current_player == 0
    return room


async def run(room: Room, seconds: float = .6) -> Client:
    client = Client()
    room.clients[client] = 0
    before = len(room.history)
    task = asyncio.create_task(room.bots(None))
    for _ in range(int(seconds / .02)):
        await asyncio.sleep(.02)
        if len(room.history) > before:
            break
    task.cancel()
    return client


def test_declines_what_you_cannot_pay() -> None:
    room = offered((2, 0, 0, 0, 0))
    assert room.forced and room.message(0)["forced"] and room.message(None)["forced"]
    client = asyncio.run(run(room))
    assert room.history[-1] == A.DECLINE or A.DECLINE in room.history[-3:]
    assert (0, "declined the offer") in room.log
    assert client.frames and not client.frames[0]["forced"]


def test_asks_when_you_could_pay() -> None:
    room = offered((0, 0, 0, 0, 1))
    assert not room.forced
    moves = len(room.history)
    asyncio.run(run(room, .4))
    assert len(room.history) == moves and room.game.current_player == 0


@pytest.mark.parametrize("humans", [2, 4])
def test_other_people_at_the_table(humans: int) -> None:
    room = offered((0, 0, 0, 0, 0), humans)
    assert room.forced
    asyncio.run(run(room))
    assert (0, "declined the offer") in room.log


class Table:
    """The built page on a connection that this test feeds."""
    def __init__(self, page: Page, url: str) -> None:
        self.page, self.first, self.socket = page, {}, None
        page.route_web_socket("**/api/games/**", self.connect)
        page.goto(url)
        page.evaluate("localStorage.setItem('game:7A000000', JSON.stringify({id:'7A000000',tokens:{x:0},invites:{}}))")
        self.url = url

    def connect(self, socket) -> None:
        self.socket = socket
        socket.on_message(lambda m: "token" in m and socket.send(json.dumps(self.first)))

    def open(self, room: Room) -> None:
        self.first = room.message(0)
        self.page.goto(self.url + "#7A000000")
        self.page.reload()
        self.page.locator("main.game").wait_for()

    def show(self, room: Room) -> None:
        self.socket.send(json.dumps(room.message(0)))


@pytest.fixture
def table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Table]:
    if not (DIST / "index.html").exists():
        pytest.skip("Build web first")
    cache = DIST.parent / ".review" / "browsers"
    if cache.is_dir():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path, games=tmp_path), host="127.0.0.1", port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        sleep(.03)
    try:
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Error:
                pytest.skip("Install Playwright Chromium")
            page, errors = browser.new_page(reduced_motion="no-preference"), []
            page.on("pageerror", lambda e: errors.append(str(e)))
            yield Table(page, f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/")
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(10)


def test_no_question_without_the_cards(table: Table) -> None:
    room = offered((2, 0, 0, 0, 0))
    table.open(room)
    expect(table.page.get_by_role("dialog")).to_have_count(0)
    room.advance(A.DECLINE)
    table.show(room)
    expect(table.page.locator(".move-caption")).to_contain_text("can’t pay for this trade")
    expect(table.page.locator(".move-caption")).to_have_count(0)


def test_asks_with_the_cards(table: Table) -> None:
    table.open(offered((0, 0, 0, 0, 1)))
    expect(table.page.get_by_role("dialog").get_by_role("button", name="Accept")).to_be_visible()


@pytest.mark.parametrize("width,height", [(1440, 900), (1280, 720), (390, 844)])
def test_an_offer_hides_nothing(table: Table, width: int, height: int) -> None:
    page = table.page
    page.set_viewport_size(dict(width=width, height=height))
    table.open(offered((0, 0, 0, 0, 1)))
    question = page.get_by_role("dialog", name="Offer from")
    expect(question).to_be_visible()
    assert not question.evaluate("d => d.matches(':modal')")  # so the page has no backdrop and stays usable
    covered = question.evaluate("""d => { const q = d.getBoundingClientRect()
        return [...document.querySelectorAll('.island, .hand, .player, .cost, .bank, .roll, .quick, header')].filter(e => {
            const r = e.getBoundingClientRect()
            return r.width && r.left < q.right && r.right > q.left && r.top < q.bottom && r.bottom > q.top }).map(e => e.className) }""")
    assert not covered
    if width < 500:  # The other players are one tap away, also while the offer waits.
        page.get_by_role("button", name="Players", exact=True).click()
        expect(page.get_by_role("dialog", name="Players")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.get_by_role("dialog", name="Players")).to_have_count(0)
    page.get_by_role("dialog").get_by_role("button", name="Decline").click()


def test_discarding_waits_for_the_dice(table: Table) -> None:
    room = Room(Config(seats=["human", "random", "random", "random"], seed=7), "7A000000", 7)
    while room.game.state.turn < 9 or room.game.current_player or room.game.state.phase.name != "PRE_ROLL":
        room.advance([i for i in room.game.legal_actions() if i < A.OFFER][-1])
    state = room.game.state
    for r in range(5):
        state.bank[r] -= 3 - state.resources[0][r]
        state.resources[0][r] = 3
    table.open(room)
    state.rng.choice = lambda _: 7
    state.rng.randint = lambda *_: 7
    roll = next(i for i in room.game.legal_actions() if A.decode(i).kind.name == "ROLL")
    room.advance(roll)
    if room.roll["total"] != 7:
        pytest.skip("The engine draws its dice in another way")
    table.show(room)
    expect(table.page.locator(".dice-stage .total")).to_have_text("7")
    assert not table.page.get_by_role("dialog").count()
    expect(table.page.get_by_role("dialog", name="Discard")).to_be_visible()
    assert not table.page.locator(".dice-stage").count()
