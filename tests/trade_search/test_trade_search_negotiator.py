"""Regression checks without a local checkpoint or training dependency."""
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl.encode import INPUT_SIZE
from catan.rl.search import SearchBot, SearchConfig
from catan.rl.trade_search import POLICIES
from catan.rl.trade_search_value import deal, paired
from catan.rl.trading import TradeBot, room_moves


def bot(mode: str | None = "active") -> TradeBot:
    rng = np.random.default_rng(51)
    shapes = {"first": (8, INPUT_SIZE), "second": (8, 8),
              "policy": (A.ACTION_SPACE_SIZE, 8), "value": (1, 8), "site": (2, 21)}
    weights = {}
    for name, shape in shapes.items():
        weights[name + ".weight"] = rng.normal(0, .1, shape).astype(np.float32)
        weights[name + ".bias"] = np.zeros(shape[0], np.float32)
    return TradeBot(weights, SearchConfig(samples=1), trade_search=mode)


def table() -> Game:
    game = Game.new(seed=521, player_trades=True)
    s = game.state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 13, 8
    s.resources = [[2, 0, 1, 1, 0], [0, 1, 0, 0, 2],
                   [0, 1, 1, 0, 2], [0, 1, 0, 1, 2]]
    s.bank = [19 - sum(col) for col in zip(*s.resources)]
    return game


OFFER = A.encode(A.Action(A.ActionType.OFFER, 0, 4))


def test_public_only_all_decisions_and_game_rng() -> None:
    player = bot()
    game = table()
    for move in (OFFER, A.ACCEPT, A.ACCEPT, A.DECLINE, A.CANCEL):
        moves = game.legal_actions()
        p = game.current_player
        s = game.state
        view = s.public_view(p)
        other = game.clone()
        # Swap hidden resources between two nonacting seats. Keep both
        # accepters able to pay. Reverse the entire unseen deck as well.
        t = other.state
        t.resources[2][2], t.resources[2][3] = 0, 1
        t.resources[3][2], t.resources[3][3] = 1, 0
        t.dev_deck.reverse()
        t.rng.seed(987)
        before = s.rng.getstate()
        chosen = player.act(game, moves)
        assert chosen in moves and chosen == player.act(game, moves)
        if p not in (2, 3):
            assert t.public_view(p) == view
            assert chosen == player.act(other, other.legal_actions())

        class Snapshot:
            pending_offer = view.pending_offer
            num_players = view.num_players

            def public_view(self, seat: int):
                assert seat == p
                return view

        class Observation:
            current_player = p
            state = Snapshot()

        # No access to State.resources, the deck, the game RNG, or clone().
        assert player.act(Observation(), moves) == chosen
        assert s.rng.getstate() == before and s.public_view(p) == view
        game.step(move)


def test_public_pledges_reserved_in_every_simulation() -> None:
    game = table()
    game.step(OFFER)
    game.step(A.ACCEPT)
    for action in (A.ACCEPT, A.ACCEPT, A.CANCEL):
        v = game.state.public_view(game.current_player)
        for seed in range(10):
            s = deal(v, Random(seed)).state
            assert s.resources[0][0] >= 1
            assert all(s.resources[q][4] >= 1 for q in v.accepted)
            assert tuple(s.bank) == v.bank and tuple(map(sum, s.resources)) == v.resource_counts
            assert tuple(s.resources[v.player]) == v.resources
            assert all(sum(col) == 19 for col in zip(*s.resources, s.bank))
        planner = bot().planner
        assert paired(planner, v) == paired(planner, v)
        game.step(action)


@pytest.mark.parametrize("mode", POLICIES)
def test_retries_never_repeat_or_exceed_budget(mode: str) -> None:
    player = bot(mode)
    game = table()
    seen = set()
    while True:
        moves = room_moves(game)
        move = player.act(game, moves)
        assert move in moves
        if move < A.OFFER:
            break
        assert move not in seen
        seen.add(move)
        game.step(move)
        for _ in range(3):
            game.step(A.DECLINE)
    assert 1 <= len(seen) <= A.MAX_OFFERS
    assert len(game.state.offers) == len(seen)


def test_risk_margin_and_partner_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    game = table()
    player = bot()
    game.step(OFFER)
    v = game.state.public_view(1)
    moves = game.legal_actions()
    estimates = {0: (.02, .1)}
    monkeypatch.setattr("catan.rl.trade_search.paired", lambda *_: estimates)
    assert player.act(game, moves) == A.DECLINE
    estimates[0] = (.02, 0.)
    assert player.act(game, moves) == A.ACCEPT
    assert player.negotiator.respond(replace(v, visible_vp=(8, 2, 2, 2)), moves) == A.DECLINE
    game.step(A.ACCEPT)
    game.step(A.ACCEPT)
    game.step(A.DECLINE)
    estimates = {1: (.02, .05), 2: (.02, .01)}
    assert player.act(game, game.legal_actions()) == A.CONFIRM + 2
    estimates = {1: (-.1, .0), 2: (-.05, .0)}
    assert player.act(game, game.legal_actions()) == A.CANCEL


@pytest.mark.parametrize("mode", POLICIES)
def test_full_game_legal_and_offer_rate(mode: str) -> None:
    player = bot(mode)
    game = Game.new(seed=12347, player_trades=True)
    offers = turns = 0
    while not game.is_over:
        moves = room_moves(game)
        action = player.act(game, moves)
        assert action in moves
        if A.OFFER <= action < A.DECLINE:
            assert action not in game.state.offers
            assert len(game.state.offers) < A.MAX_OFFERS
            offers += 1
        turns += action == A.END_TURN
        game.step(action)
    assert 0 < offers <= turns * (1 + 734 / 1827)


@pytest.mark.parametrize("enabled", [True, False])
def test_default_matches_original_and_trades_off_is_identical(enabled: bool) -> None:
    default = bot(None)
    opt_in = bot()
    planner = SearchBot(default.weights, default.planner.config)
    advisor = HeuristicBot()
    game = Game.new(seed=192, player_trades=enabled, max_turns=45)
    while not game.is_over:
        moves = room_moves(game)
        ordinary = [m for m in moves if m < A.ACTION_SPACE_SIZE]
        if game.state.pending_offer is not None:
            expected = advisor.act(game, moves)
        else:
            expected = planner.act(game, ordinary)
            if expected == A.END_TURN and len(moves) > len(ordinary):
                suggestion = advisor.act(game, moves)
                if suggestion >= A.OFFER:
                    expected = suggestion
        assert default.act(game, moves) == expected
        if not enabled:
            assert opt_in.act(game, moves) == expected
        game.step(expected)
