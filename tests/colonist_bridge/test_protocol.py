import json
from pathlib import Path
from random import Random
from unittest.mock import Mock

import pytest

from catan.bridge import colonist as site
from catan.bridge.runtime import Options, Player
from catan.engine import Action, ActionType, Board, Phase, decode, encode
from catan.rl.search import determinize

msgpack = pytest.importorskip("msgpack")

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str = "opening") -> dict:
    return json.loads((FIXTURES / (name + ".json")).read_text())


def feed(state: site.ColonistState, payload: dict, full: bool = False) -> None:
    if full:
        state.receive(msgpack.packb({"data": {"type": 4, "payload": payload}}))
    else:
        state.receive(json.dumps({"data": {"type": 91, "payload": {"diff": payload}}}))
    assert not state.problem


def test_recorded_board_and_setup() -> None:
    data = load()
    state = site.ColonistState()
    feed(state, data["snapshot"], True)
    layout = state.layout
    assert layout
    b = layout.board
    assert b.resources == (4, 0, 2, 0, 2, 3, 3, 0, 2, 4, 1, 3, 0, 3, 4, 1, -1, 1, 2)
    assert b.numbers == (3, 8, 10, 6, 4, 5, 9, 2, 9, 11, 6, 12, 5, 10, 3, 11, 0, 8, 4)
    assert b.harbors == (3, 5, 5, 4, 2, 5, 5, 1, 0)
    for edge, port in zip(Board.harbor_edges, b.harbors):
        assert all(b.vertex_harbor[v] == port for v in Board.edge_vertices[edge])
    for sequence, n in zip((layout.tiles, layout.corners, layout.edges), (19, 54, 72)):
        assert sorted(sequence) == list(range(n))
    for i, diff in enumerate(data["diffs"]):
        feed(state, diff)
        v = state.view()
        assert v.phase == (Phase.SETUP_ROAD if i % 2 == 0 else Phase.SETUP_SETTLEMENT)
        assert v.setup_index == (i+1)//2
        if i == 0:
            assert layout.corners[v.setup_vertex] == 40
            game = determinize(v, Random(1))
            assert 5 + layout.edges.index(48) in game.legal_actions()
    assert v.resource_counts == (0, 3) and v.road_lengths == (1, 1)
    assert v.visible_vp == (1, 2)
    assert determinize(v, Random(2)).state.public_view(v.player) == v


def test_private_and_sampled_hands(tmp_path: Path) -> None:
    raw = load("board")
    game = raw["gameState"]
    game["currentState"].update(actionState=0, completedTurns=10, currentTurnPlayerColor=1)
    game["diceState"].update(diceThrown=True, dice1=4, dice2=5)
    game["bankState"]["resourceCards"].update({"1": 17, "5": 18})
    game["playerStates"]["1"]["resourceCards"]["cards"] = [1, 5]
    dev = game["mechanicDevelopmentCardsState"]
    dev["bankDevelopmentCards"]["cards"] = [10]*21
    dev["players"]["1"]["developmentCards"]["cards"] = [14, 12]
    dev["players"]["2"]["developmentCardsUsed"] = [11]
    game["playerStates"]["2"]["victoryPointsState"] = {"2": 1, "4": "secret"}
    log = tmp_path / "frames"
    views = []
    for hidden in ("secret", 1):
        state = site.ColonistState(log)
        game["playerStates"]["2"]["resourceCards"]["cards"] = [hidden]
        dev["players"]["2"]["developmentCards"]["cards"] = [hidden]
        feed(state, raw, True)
        v = state.view()
        views.append(v)
        assert v.resources == (1, 0, 0, 0, 1) and v.dev_cards == (0, 1, 0, 0, 1)
        assert v.turn == 7 and v.dice_roll == 9 and v.longest_road == 0
        assert v.my_vp == 1 and v.knights == (1, 0) and v.phase == Phase.MAIN
        assert determinize(v, Random(7)).state.resources[0] == [1, 0, 0, 0, 0]
    assert views[0] == views[1] and "secret" not in log.read_text()
    replay = site.ColonistState()
    for line in log.read_text().splitlines():
        replay.receive(line)
    assert replay.view() == views[0]


def test_all_action_ids_round_trip() -> None:
    state = site.ColonistState()
    feed(state, load("board"), True)
    view, layout, order = state.view(), state.layout, (2, 1, 4, 3)
    assert layout
    commands = {}
    for i in range(330):
        calls = site.translate([i], view, layout, order)
        commands[repr(calls)] = i
        assert encode(decode(i)) == i
    assert len(commands) == 330
    assert site.translate([185, 185, 189], view, layout, order)[0].args == ([1, 1, 5],)
    for v in range(54):
        action = encode(Action(ActionType.BUILD_SETTLEMENT, v))
        call, = site.translate([action], view, layout, order)
        assert call.method == "confirmBuildSettlement" and layout.corners.index(call.args[0]) == v
    for e in range(72):
        call, = site.translate([5 + e], view, layout, order)
        assert layout.edges.index(call.args[0]) == e
    for t in range(19):
        tile, victim = site.translate([230 + t * 5 + 4], view, layout, order)
        assert layout.tiles.index(tile.args[0]) == t and victim.args == (3,)
    trade, = site.translate([210], view, layout, order)
    assert trade.args[0] == dict(creator=1, isBankTrade=True, offeredResources=[1]*4, wantedResources=[2])


@pytest.mark.parametrize("bad", ["ranked", "https://colonist.io/play", "https://colonist.io/#ranked",
                                 "https://colonist.io.evil/#ABCDEF", "http://localhost:8000", "a?b=c",
                                 "https://colonist.io/#ABCD?ranked", "https://colonist.io/#spectate"])
def test_reject_non_invites(bad: str) -> None:
    with pytest.raises(ValueError):
        site.room_code(bad)
    assert site.room_code("https://colonist.io/#AB12cd") == "AB12cd"


def test_challenge_and_private_lobby_gate(tmp_path: Path) -> None:
    guest = load("guest")
    assert guest["challenge"] and not any(visible for _, _, visible in guest["dom"])
    page = Mock(url=site.room_url("abcd"))
    page.title.return_value = "Colonist"
    page.locator.return_value.count.return_value = 0
    page.locator.return_value.is_visible.return_value = True
    client = site.Client(page, "abcd", tmp_path / "logs")
    assert client.inspect() == "unverified"
    client.navigation(Mock(url="https://challenges.cloudflare.com/"))
    assert client.inspect() == "manual"
    with pytest.raises(RuntimeError):
        client.send(site.Call("clickedDice"))
    page.evaluate.assert_not_called()
    client.challenge = False
    page.url = "https://colonist.io/login"
    assert client.inspect() == "manual"
    page.url = site.room_url("different")
    assert client.inspect() == "redirect"


def test_approval_and_desync() -> None:
    client = Mock(feed=site.ColonistState())
    client.decline.return_value = False
    opening = load()
    feed(client.feed, opening["snapshot"], True)
    bot = Player(Options(name="Skipper", room="abcd", delay=0, private=True, auto=False))
    bot.tick(client)
    token = bot.snapshot()["suggestion"]["token"]
    bot.control("approve", token)
    feed(client.feed, opening["diffs"][0])
    bot.tick(client)
    client.send.assert_not_called()
    with pytest.raises(ValueError):
        bot.control("approve", token)
    bot.control("approve", bot.snapshot()["suggestion"]["token"])
    bot.tick(client)
    assert client.send.call_count == 1
    bot.proposal.sent -= 10
    bot.tick(client)
    assert client.send.call_args.args[0] == site.Call("requestGameState")
    bot.proposal.sent -= 10
    bot.tick(client)
    assert client.send.call_count == 2
    assert bot.snapshot()["paused"] and not bot.snapshot()["auto"]
