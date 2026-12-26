from pathlib import Path
from random import Random

import pytest

from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.offers import OfferSearch, ReplyModel, holding, settled
from catan.rl.portable import PortableBot
from catan.rl.search import determinize
from catan.rl.trade_search_value import terms
from catan.rl.trading import room_moves

MODEL = Path("checkpoints/v11a-both/hard.npz")
pytestmark = pytest.mark.skipif(not MODEL.exists() or native._LIB is None, reason="needs the Hard AI and the compiled library")


@pytest.fixture(scope="module")
def trader():
    return PortableBot(MODEL).trader


def positions(trader, seed: int, count: int):
    """Main phases in which the acting seat may make an offer."""
    game, found = Game.new(4, seed=seed, player_trades=True), []
    while not game.is_over and len(found) < count:
        moves = room_moves(game)
        if game.state.pending_offer is None and moves[-1] >= A.OFFER:
            found.append((game.clone(), moves))
        game.step(moves[0] if len(moves) == 1 else trader.advisor.act(game, moves))
    return found


def test_settled_view_matches_the_engine(trader):
    checked = 0
    for game, moves in positions(trader, 2_722_000_000_000, 25):
        p = game.current_player
        for offer in (i for i in moves if i >= A.OFFER):
            _, _, t, m = terms(offer)
            q = next((q for q in range(4) if q != p and game.state.resources[q][t] >= m), None)
            if q is None:
                continue
            view, trial = game.state.public_view(p), game.clone()
            trial.step(offer)
            while trial.current_player != p:
                replies = trial.legal_actions()
                trial.step(A.ACCEPT if trial.current_player == q else A.DECLINE if A.DECLINE in replies else replies[0])
            trial.step(A.CONFIRM + q)
            after, real = settled(view, offer, q), trial.state.public_view(p)
            assert (after.resources, after.resource_counts, after.bank) == (real.resources, real.resource_counts, real.bank)
            checked += 1
            break
    assert checked >= 10


def test_offers_only_what_the_reply_model_expects_to_be_taken(trader):
    asked = []

    def nobody(view, offers):
        asked.extend(offers)
        return {i: {} for i in offers}

    shy = OfferSearch(trader.planner, "selective", None, nobody)
    for game, moves in positions(trader, 2_722_000_000_001, 15):
        view = game.state.public_view(game.current_player)
        assert shy.propose(view, moves, A.END_TURN) == A.END_TURN
    assert asked and all(A.OFFER <= i < A.DECLINE for i in asked)


def test_choices_are_legal_repeatable_and_leave_the_game_alone(trader):
    def holders(view, offers):
        return {i: {q: 1. for q in range(4) if q != view.player and view.resource_counts[q] >= terms(i)[3]} for i in offers}

    bot, made = OfferSearch(trader.planner, "selective", None, holders), 0
    for game, moves in positions(trader, 2_722_000_000_002, 15):
        view = game.state.public_view(game.current_player)
        choice = bot.propose(view, moves, A.END_TURN)
        assert choice in moves and choice == bot.propose(view, moves, A.END_TURN)
        assert view == game.state.public_view(game.current_player)
        made += choice != A.END_TURN
    assert made


def test_holding_matches_dealt_hands(trader):
    game, _ = positions(trader, 2_722_000_000_003, 25)[-1]
    view, rng = game.state.public_view(game.current_player), Random(1)
    hands = [determinize(view, rng).state.resources for _ in range(4000)]
    for q in (q for q in range(4) if q != view.player):
        for r in range(5):
            for count in 1, 2:
                share = sum(hand[q][r] >= count for hand in hands) / len(hands)
                assert holding(view, q, r, count) == pytest.approx(share, abs=.04)


def test_replies_use_only_public_information(trader):
    model, compared = ReplyModel(trader.planner, trader.negotiator.policy), 0
    for game, moves in positions(trader, 2_722_000_000_004, 25):
        view, other = game.state.public_view(game.current_player), game.clone()
        offers = [i for i in moves if i >= A.OFFER][:6]
        chances = model(view, offers)
        assert set(chances) == set(offers) and all(0 < x < 1 for rivals in chances.values() for x in rivals.values())
        a, b = [q for q in range(4) if q != view.player][:2]
        hands = other.state.resources
        if sum(hands[a]) == sum(hands[b]) and hands[a] != hands[b]:  # Swap two hidden hands of equal size.
            hands[a], hands[b] = hands[b], hands[a]
            assert model(other.state.public_view(view.player), offers) == chances
            compared += 1
    assert compared


def test_honest_offers_are_legal_and_repeatable(trader):
    bot = OfferSearch(trader.planner, "selective", None)
    for game, moves in positions(trader, 2_722_000_000_005, 15):
        view = game.state.public_view(game.current_player)
        choice = bot.propose(view, moves, A.END_TURN)
        assert choice in moves and choice == bot.propose(view, moves, A.END_TURN)
