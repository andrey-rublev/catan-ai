"""Islands of other shapes: the rules, what players may know, and the app around them."""
from random import Random

from fastapi.testclient import TestClient
import pytest

from catan.bots import HeuristicBot
from catan.engine import DESERT, ISLANDS, Game, Phase, actions as A, decode, encode, make_board
from catan.server import history
from catan.server.app import create_app
from catan.server.coach import advisor, suggest
from catan.server.room import Config, Room
from catan.server.views import board_data, turn_events

FOGGY = [name for name in ISLANDS if make_board(name, 1).fog]


def bots(name, seed, watch=lambda game, move: None):
    game, bot = Game.new(4, seed=seed, player_trades=True, island=name), HeuristicBot()
    while not game.is_over:
        moves = game.legal_actions()
        move = bot.act(game, moves)
        watch(game, move)
        game.step(move)
    return game


def finished(name, seed=5):
    room = Room(Config(seats=["neural"] * 4, seed=seed, island=name), "00000001", seed)
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
    return room


def test_every_action_has_one_number_and_the_old_ones_stay():
    assert (A.ROADS[71], A.SETTLEMENTS[0], A.CITIES[53], A.robber_id(18, 3)) == (76, 77, 184, A.SINGLE_PLENTY - 1)
    assert [encode(decode(i)) for i in range(A.TRADE_ACTION_SPACE_SIZE, A.MAP_ACTION_SPACE_SIZE)] == [
        *range(A.TRADE_ACTION_SPACE_SIZE, A.MAP_ACTION_SPACE_SIZE)]
    with pytest.raises(ValueError):
        decode(A.MAP_ACTION_SPACE_SIZE)


@pytest.mark.parametrize("name", ISLANDS)
def test_boards(name):
    for seed in range(20):
        b = make_board(name, seed)
        assert b == make_board(name, seed)
        assert all((n == 0) == (r == DESERT) for r, n in zip(b.resources, b.numbers))
        assert not any(b.numbers[t] in (6, 8) and b.numbers[n] in (6, 8) for t in range(len(b.numbers)) for n in b.tile_neighbors[t])
        corners = [v for e in b.harbor_edges for v in b.edge_vertices[e]]
        assert len(set(corners)) == 2 * len(b.harbors)
        assert not any(u in b.vertex_neighbors[v] for i, v in enumerate(corners) for u in corners[i // 2 * 2 + 2:])
        assert len(b.edge_vertices) <= len(A.ROADS) and len(b.vertex_xy) <= len(A.CITIES)
        assert b.first_robber() not in b.fog and len(b.fog) == len(b.pool[0])


def test_woodland_is_the_ring_of_forest():
    b = make_board("woodland", 1)
    assert (len(b.tile_xy), len(b.fog), b.resources.count(0), b.harbors) == (55, 30, 24, (0,) * 6)


@pytest.mark.parametrize("name", ISLANDS)
def test_whole_games_keep_the_rules(name):
    for seed in range(4):
        def watch(game, move):
            s = game.state
            assert all(sum(pile) == 19 for pile in zip(s.bank, *s.resources))
            assert set(s.hidden) == set(s.board.fog)
            kind, tile, _ = decode(move)
            assert kind.name != "MOVE_ROBBER" or tile not in s.board.fog
            # A road that reaches a corner leaves nothing hidden there.
            for (u, v), owner in zip(s.board.edge_vertices, s.roads):
                assert owner < 0 or not any(t in s.board.fog for w in (u, v) for t in s.board.vertex_tiles[w])
        game = bots(name, seed, watch)
        assert game.winner is not None


@pytest.mark.parametrize("name", FOGGY)
def test_whoever_finds_land_takes_a_card(name):
    seen = 0

    def watch(game, move):
        nonlocal seen
        after = game.clone()
        after.step(move)
        s, t = game.state, after.state
        found = [t.board.resources[i] for i in s.board.fog if i not in t.board.fog]
        if decode(move).kind.name == "BUILD_ROAD" and found:
            p, paid = s.current_player, s.phase == Phase.MAIN
            gain = [y - x + (paid and r < 2) for r, (x, y) in enumerate(zip(s.resources[p], t.resources[p]))]
            assert gain == [found.count(r) for r in range(5)] or min(t.bank) == 0
            events = turn_events(move, s.public_view(p), t.public_view(p))
            assert [e["resource"] for e in events if e["kind"] == "reveal"] == found
            assert [sum(e["count"] for e in events if e["kind"] == "production" and e["resource"] == r) for r in range(5)] == gain
            seen += 1
    for seed in range(12):
        bots(name, seed, watch)
    assert seen


@pytest.mark.parametrize("name", FOGGY)
def test_nobody_is_told_what_is_hidden(name):
    a, b = (Game.new(4, seed=3, island=name) for _ in range(2))
    tiles = list(b.state.hidden)
    b.state.hidden = dict(zip(tiles, [b.state.hidden[t] for t in reversed(tiles)]))
    assert a.state.hidden != b.state.hidden
    assert a.state.public_view(0) == b.state.public_view(0)
    shown = board_data(a.state.public_view(0).board)
    assert not any(shown["numbers"][t] or shown["resources"][t] != DESERT for t in shown["fog"])
    assert "pool" not in shown and "hidden" not in shown
    # The seed of the island is shown to players. The land under the clouds comes from the room's own secret number.
    rooms = [Room(Config(seats=["heuristic"] * 4, seed=7, island=name), "00000001", secret) for secret in (1, 2)]
    assert rooms[0].game.state.board == rooms[1].game.state.board
    assert rooms[0].game.state.hidden != rooms[1].game.state.hidden


def test_first_settlements_stand_on_known_land():
    for name in ISLANDS:
        game, rng = Game.new(4, seed=2, island=name), Random(1)
        board = game.state.board
        first = [decode(i).a for i in game.legal_actions()]
        assert first and all(any(board.numbers[t] for t in board.vertex_tiles[v]) for v in first)
        assert not any(t in board.fog for v in first for t in board.vertex_tiles[v])
        while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            game.step(rng.choice(game.legal_actions()))
        assert sum(game.state.buildings) == 8


@pytest.mark.parametrize("name", FOGGY)
def test_a_corner_is_left_even_when_the_known_land_is_full(name):
    for seed in range(60):
        game, rng = Game.new(4, seed=seed, island=name), Random(seed)
        while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            game.step(rng.choice(game.legal_actions()))
        s = game.state
        assert sum(s.buildings) == 8 and all(sum(pile) == 19 for pile in zip(s.bank, *s.resources))


@pytest.mark.parametrize("name", ISLANDS)
def test_replay_save_and_coach(name, tmp_path):
    room = finished(name)
    assert {p.kind for p in room.policies.values()} == {"heuristic"}  # Hard doesn't know these islands.
    room.save(tmp_path)
    again = Room.load(tmp_path / "00000001.json")
    assert again.message(None) == room.message(None)
    replay, decisions = history.capture(room)
    assert history.Replay.model_validate_json(replay.model_dump_json()) == replay
    last = room.game.state.board
    assert [replay.land[t] for t in replay.land] == [(last.resources[t], last.numbers[t]) for t in replay.land]
    assert set(replay.steps[-1].fog) == set(last.fog)
    view, legal = next((views[g], legal) for views, legal, _ in decisions[200:] for g in [views[0].current_player] if len(legal) > 3)
    policy = advisor(4, True, None, view.board.name)
    assert policy.kind == "heuristic" and suggest(view, legal, policy)["candidates"]


def test_a_road_that_finds_land_can_not_be_taken_back():
    results = set()
    for seed in range(12):
        for choice in range(3):
            room = Room(Config(seats=["human", *["heuristic"] * 3], seed=seed, island="woodland"), "00000001", seed)
            room.advance(room.game.legal_actions()[0])
            room.advance(room.game.legal_actions()[choice % len(room.game.legal_actions())])
            while room.game.current_player:
                room.advance(room.policies[room.game.current_player].choose(room.game))
            room.advance(room.game.legal_actions()[-1])
            hidden = room.game.state.board.fog
            assert room.earlier  # the second settlement can still be taken back
            room.advance(room.game.legal_actions()[choice % len(room.game.legal_actions())])
            found = room.game.state.board.fog != hidden
            assert bool(room.earlier) == (not found and room.game.current_player == 0)
            results.add(found)
    assert results == {True, False}


def test_app(tmp_path):
    with TestClient(create_app(tmp_path / "saves", games=tmp_path / "games")) as client:
        assert [island["id"] for island in client.get("/api/islands").json()] == list(ISLANDS)
        for name in ISLANDS:
            assert client.get("/api/board", params=dict(seed=1, island=name)).json()["name"] == name
        assert client.get("/api/board", params=dict(seed=1)).json()["fog"] == []
        assert client.get("/api/board", params=dict(seed=1, island="atlantis")).status_code == 404
        seats = ["human", *["heuristic"] * 3]
        assert client.post("/api/games", json=dict(seats=seats, island="atlantis")).status_code == 422
        assert client.post("/api/games", json=dict(seats=seats, island="frontier")).status_code == 200
        room = finished("frontier")
        replay, _ = history.capture(room)
        replay.save(tmp_path / "games", "0000000A")
        shown = client.get("/api/history/0000000A").json()
        assert set(shown["board"]["fog"]) == set(room.game.state.board.fog)
        assert client.get("/api/profile").json()["games"] == 0
