from pathlib import Path

import pytest

from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.offers import OfferSearch, settled
from catan.rl.portable import PortableBot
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

    def nobody(view, offer):
        asked.append(offer)
        return ()

    shy = OfferSearch(trader.planner, "selective", None, nobody)
    for game, moves in positions(trader, 2_722_000_000_001, 15):
        view = game.state.public_view(game.current_player)
        assert shy.propose(view, moves, A.END_TURN) == A.END_TURN
    assert asked and all(A.OFFER <= i < A.DECLINE for i in asked)


def test_choices_are_legal_repeatable_and_leave_the_game_alone(trader):
    def holders(view, offer):
        _, _, t, m = terms(offer)
        return [q for q in range(4) if q != view.player and view.resource_counts[q] >= m][:1]

    bot, made = OfferSearch(trader.planner, "selective", None, holders), 0
    for game, moves in positions(trader, 2_722_000_000_002, 15):
        view = game.state.public_view(game.current_player)
        choice = bot.propose(view, moves, A.END_TURN)
        assert choice in moves and choice == bot.propose(view, moves, A.END_TURN)
        assert view == game.state.public_view(game.current_player)
        made += choice != A.END_TURN
    assert made
