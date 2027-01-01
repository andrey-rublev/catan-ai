"""Hard and Expert at tables of two and three, where the missing players are empty seats."""
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl.empty_seats import EmptySeats, fill, fill_view
from catan.rl.encode import encode
from catan.rl.trading import room_moves
from catan.server import coach
from catan.server.policies import Policy
from catan.server.room import Config, Room
from catan.table import advice
from catan.table.events import Event
from catan.table.session import Session
from catan.table.tracker import Island, Start

from tests.table.replay import Reporter


def positions(n: int, seed: int):
    """Every decision of a game between Medium bots."""
    game, bots = Game.new(n, seed=seed, player_trades=True), [HeuristicBot() for _ in range(n)]
    while not game.is_over:
        yield game
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves))


@pytest.mark.parametrize("n", [2, 3])
def test_every_position_keeps_its_moves_and_its_view(n):
    for i, game in enumerate(positions(n, 11)):
        if i % 7 and game.state.turn > 2:
            continue
        before, p = game.state.public_view(game.current_player), game.current_player
        full = fill(game.state)
        assert Game(full).legal_actions() == game.legal_actions()
        assert full.public_view(p) == fill_view(before)
        assert game.state.public_view(p) == before  # The real game stays as it was.
        assert np.isfinite(encode(fill_view(before)).flat()).all()
        assert full.num_players == 4 and not any(sum(h) for h in full.resources[n:])


def test_turns_keep_their_round_and_seat():
    for game in positions(3, 4):
        s, full = game.state, fill(game.state)
        if s.turn:
            assert (full.turn - 1) // 4 == (s.turn - 1) // 3 and (full.turn - 1) % 4 == s.turn_player
        elif s.setup_index >= 3:
            assert full.setup_index == s.setup_index + 2


def test_four_players_need_nothing():
    game = Game.new(4, seed=1)
    view = game.state.public_view(0)
    assert fill_view(view) is view and fill(game.state).public_view(0) == view


@pytest.mark.parametrize("n", [2, 3])
def test_hard_plays_a_whole_game(n):
    policy = Policy("neural", None, trades=True)
    if policy.kind != "neural":
        pytest.skip("needs the trained model")
    bot, game = EmptySeats(policy.bot), Game.new(n, seed=21, player_trades=True)
    others = [HeuristicBot() for _ in range(n)]
    while not game.is_over:
        moves, p = room_moves(game), game.current_player
        move = moves[0] if len(moves) == 1 else (bot if p == 0 else others[p]).act(game, moves)
        assert move in moves or move in game.legal_actions()
        game.step(move)
    assert game.winner is not None


@pytest.mark.parametrize("n", [2, 3])
def test_expert_advises_a_small_table(n):
    model = advice.policy(n)
    if model.kind != "expert":
        pytest.skip("needs the trained model")
    game, rng = Game.new(n, seed=6), Random(6)
    session = Session(Start(island=Island.of(game.state.board), players=["Alex", "Sam", "Priya"][:n], me=0, colors=["red", "blue", "white"][:n]))
    report = Reporter(game, 0)
    out = advice.advise(session.tracker)  # The very first settlement.
    assert out["source"] == "Expert" and out["moves"][0]["kind"] == "BUILD_SETTLEMENT"
    while len(session.tracker.log) < 50 or game.state.phase != Phase.PRE_ROLL or game.state.turn_player:
        event = report.step(rng.choice(game.legal_actions()))
        if event:
            session.enter(event)
    session.enter(Event(kind="roll", total=2))
    out = advice.advise(session.tracker)
    assert out["source"] == "Expert" and out["moves"] and all(m["label"] for m in out["moves"])
    assert len(out["chances"]) == n and sum(out["chances"]) == pytest.approx(1, abs=.01)


@pytest.mark.parametrize("n", [2, 3])
def test_the_app_plays_and_coaches_small_tables(n):
    room = Room(Config(seats=["neural", "expert", "neural"][:n], seed=5), "00000001", 5)
    if room.policies[0].kind != "neural":
        pytest.skip("needs the trained model")
    # Without the compiled library Expert plays as Hard.
    kinds = ["neural", Policy("expert", None, trades=True).kind, "neural"][:n]
    assert [room.policies[i].kind for i in range(n)] == kinds
    assert room.policies[0].search
    for _ in range(40):
        seat = room.game.current_player
        room.advance(room.policies[seat].choose(room.game))
    assert [room.policies[i].kind for i in range(n)] == kinds  # No fallback to Medium.
    model, state = coach.advisor(n, True), room.game.state
    rows = coach.win_chances(model, [state.public_view(p) for p in range(n)], n)
    assert rows.sum() == pytest.approx(1)
    view = state.public_view(room.game.current_player)
    answer = coach.suggest(view, room.game.legal_actions(), model)
    assert answer["source"] == "Hard + search"
    assert all(0 <= c["chance"] <= 1 for c in answer["candidates"])


def test_custom_islands_stay_with_medium():
    assert coach.advisor(3, True, island="woodland").kind == "heuristic"
