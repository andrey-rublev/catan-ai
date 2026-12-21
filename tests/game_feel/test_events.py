"""Check the public effects against actual moves and bank payouts."""
from pathlib import Path

from fastapi.testclient import TestClient

from catan.engine import Action, ActionType, Game, Phase, decode, encode
from catan.server.app import create_app
from catan.server.history import Replay, capture
from catan.server.room import Config, Room
from catan.server.views import turn_events


def test_production_capped_by_actual_bank_payout() -> None:
    state = Game.new(4, 17, beginner=True).state
    state.phase = Phase.PRE_ROLL
    state.turn = 1
    state.rng.choice = lambda _: 2
    state.owners[1], state.buildings[1] = 0, 2
    state.bank[2] = 1
    roll = encode(Action(ActionType.ROLL))
    before = state.public_view(0)
    Game(state).step(roll)
    dice, payout = turn_events(roll, before, state.public_view(0))
    assert dice == {"kind": "dice", "total": 2}
    assert payout["count"] == 1 and payout["resource"] == 2
    assert payout["player"] == 0 and payout["tile"] in state.board.vertex_tiles[1]


def test_effects_and_recap(tmp_path: Path) -> None:
    room = Room(Config(seed=1729, seats=["army", "port", "road", "city"]), "A1234567", 42)
    observed = set()
    histogram = [0] * 11
    income = [0] * 4
    awards = []
    while not room.game.is_over:
        p = room.game.current_player
        before = room.message(None)
        move = room.policies[p].choose(room.game)
        room.advance(move)
        state = room.message(None)
        events = state["events"]
        assert state["rev"] == before["rev"] + 1
        assert events == room.message(p)["events"]
        kind, a, b = decode(move)
        if kind.name == "ROLL":
            total = state["dice_roll"]
            histogram[total - 2] += 1
            assert events[0] == {"kind": "dice", "total": total}
            gains = [0] * 4
            for event in events[1:]:
                assert event["kind"] == "production"
                tile = event["tile"]
                assert tile != state["robber"]
                assert state["board"]["numbers"][tile] == total
                assert state["board"]["resources"][tile] == event["resource"]
                gains[event["player"]] += event["count"]
                income[event["player"]] += event["count"]
                observed.add("production")
            assert gains == state["roll"]["gains"]
        elif kind.name == "MOVE_ROBBER":
            assert events[0] == {"kind": "robber", "origin": before["robber"], "tile": a}
            if b >= 0:
                assert events[1:] == [{"kind": "steal", "source": b, "player": p, "count": 1}]
                observed.add("steal")
        elif kind.name in ("TRADE", "CONFIRM"):
            trade, = events
            assert trade["kind"] == "trade" and trade["player"] == p
            assert trade["partner"] == (a if kind.name == "CONFIRM" else None)
            assert trade["take"][1] - trade["give"][1] == (
                state["resource_counts"][p] - before["resource_counts"][p])
            observed.add(kind.name)
        elif kind.name.startswith("BUILD_"):
            assert events == [{"kind": "build", "piece": kind.name[6:].lower(), "site": a, "player": p}]
            observed.add(events[0]["piece"])
        for title in ("largest_army", "longest_road"):
            if state[title] != before[title]:
                awards.append(dict(move=state["rev"], title=title, holder=state[title]))
    assert observed == {"production", "steal", "TRADE", "CONFIRM", "road", "city", "settlement"}
    replay, _ = capture(room)
    replay.save(tmp_path, room.code)
    with TestClient(create_app(games=tmp_path)) as client:
        data = client.get(f"/api/history/{room.code}").json()
    recap = data["recap"]
    assert [sum(row.values()) for row in recap["vp"]] == data["scores"] == state["scores"]
    assert recap["rolls"] == histogram
    assert list(map(sum, recap["earned"])) == income
    assert recap["awards"] == awards
    assert Replay.model_validate(replay.model_dump(exclude={"recap"})).recap is None
