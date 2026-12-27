"""Public history, loader parity and separation from the released bots."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl import native, offer_mixed, release_gate
from catan.rl.offer_mixed import Beliefs, FairReplySearch, MIXED, MixedOfferSearch, SlowMixedSearch, fair_replies, slow_offers
from catan.rl.offers import OfferSearch, search_offers
from catan.rl.portable import PortableBot
from catan.rl.trade_search import Negotiator
from catan.rl.trader_install_config import trade_mode
from catan.rl.trading import TradeBot, room_moves

BASE = 2_750_000_400_000
HARD = Path("checkpoints/v11a-both/hard.npz")
CHECKPOINT = HARD.with_name("best.pt")
compiled = pytest.mark.skipif(native._LIB is None or not HARD.exists(), reason="needs native Hard")


def build() -> TradeBot:
    model = PortableBot(HARD).model
    return TradeBot(model.weights, model.search, values=model.values, trade_search="offers2")


def positions(seed: int):
    game = Game.new(seed=seed, player_trades=True)
    medium = HeuristicBot()
    while not game.is_over:
        moves = room_moves(game)
        if game.state.pending_offer is None and moves[-1] >= A.OFFER:
            yield game, moves
        game.step(medium.act(game, moves))


def test_two_experts_update_only_the_replying_seat() -> None:
    beliefs = Beliefs(np.array([[1.], [-1.]]))
    start, probs = beliefs.predict(2, np.ones(1))
    beliefs.update(2, probs, True)
    posterior = probs[0] / (probs[0] + 6 * probs[1])
    assert beliefs.hard[2] == pytest.approx(posterior)
    assert beliefs.predict(2, np.ones(1))[0] > start
    assert beliefs.predict(3, np.ones(1))[0] == start
    beliefs.update(2, probs, False)
    assert beliefs.predict(2, np.ones(1))[0] == pytest.approx(start)


@compiled
def test_fresh_predictions_and_moves_survive_hidden_hand_swap() -> None:
    a, b = build(), build()
    count = 0
    for game, moves in positions(BASE):
        p = game.current_player
        hands = game.state.resources
        pair = next(((u, v) for u, v in combinations(range(4), 2)
                     if p not in (u, v) and sum(hands[u]) == sum(hands[v]) and hands[u] != hands[v]), None)
        if pair is None:
            continue
        u, v = pair
        other = game.clone()
        cards = other.state.resources
        cards[u], cards[v] = cards[v], cards[u]
        before, after = game.state.public_view(p), other.state.public_view(p)
        assert before == after
        offers = [i for i in moves if i >= A.OFFER]
        predictions = []
        for trader, view in ((a, before), (b, after)):
            ask = trader.negotiator.ask
            ask.forget()
            predictions.append(ask(view, offers))
            ask.forget()
        assert predictions[0] == predictions[1]
        assert a.act(game, moves) == b.act(other, moves)
        count += any(predictions[0].values())
        if count == 4:
            break
    assert count


@compiled
@pytest.mark.parametrize("accepted", [False, True])
def test_only_observed_response_updates_once_and_resets(accepted: bool) -> None:
    bot = build()
    search = bot.negotiator
    for game, moves in positions(BASE + 1):
        p = game.current_player
        view = game.state.public_view(p)
        search.observe(view)
        chosen = search.propose(view, moves, A.END_TURN)
        if chosen == A.END_TURN:
            continue
        # Do not learn a hypothetical reply from another search of the same state.
        search.observe(view)
        assert not search.replies.beliefs.hard
        estimates = {q: values for (i, q), values in search.replies.estimates.items() if i == chosen}
        assert estimates
        acceptors = (next(iter(estimates)),) if accepted else ()
        reply = replace(view, offers=(*view.offers, chosen), accepted=acceptors,
                        pending_offer=chosen if accepted else None)
        search.observe(reply)
        posterior = search.replies.beliefs.hard.copy()
        assert posterior.keys() == estimates.keys()
        for q, predicted in estimates.items():
            likelihood = predicted if q in acceptors else 1 - predicted
            assert posterior[q] == pytest.approx(likelihood[0] / (likelihood[0] + 6 * likelihood[1]))
        search.observe(reply)
        assert search.replies.beliefs.hard == posterior
        search.observe(replace(view, turn=0))
        assert not search.replies.beliefs.hard
        return
    pytest.fail("No proposals found")


@compiled
def test_expert_replaces_mixed_search_and_native_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    bot = build()
    assert trade_mode("offers2") == "offers2"
    assert type(bot.negotiator) is MixedOfferSearch
    search_offers(bot)
    assert type(bot.negotiator) is OfferSearch
    assert bot.planner.ranker is None and bot.planner.leaves is None
    monkeypatch.setattr(native, "_LIB", None)
    assert type(build().negotiator) is Negotiator


@compiled
def test_loaders_and_gate_use_same_history(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    if not CHECKPOINT.exists():
        pytest.skip("needs Torch Hard")
    from catan.rl.agent import NeuralBot

    dest = tmp_path / "candidate.pt"
    player = release_gate._prepare(CHECKPOINT, dest, offers2=True)
    hashes = release_gate._inputs(CHECKPOINT, CHECKPOINT, None, offers2=True)
    assert hashes["replies"] == release_gate._digest(MIXED)
    torch = NeuralBot(dest, trades=True)
    portable = PortableBot(player.weights)
    cached = release_gate._CachedTrader(player)
    assert all(type(bot.negotiator) is MixedOfferSearch for bot in
               (torch.negotiating, portable.trader, cached))
    game, rival = Game.new(seed=BASE + 2, player_trades=True), HeuristicBot()
    offers = 0
    while not game.is_over and offers < 5:
        moves = room_moves(game)
        if game.current_player == 0 and len(moves) > 1:
            action = torch.act(game, moves)
            assert action in moves and action == portable.act(game, moves) == cached.act(game, moves)
            offers += A.OFFER <= action < A.DECLINE
        else:
            action = rival.act(game, moves)
        game.step(action)
    assert offers and not cached.cache
    history = torch.negotiating.negotiator.replies.beliefs.hard
    assert history and history == cached.negotiator.replies.beliefs.hard


@compiled
def test_slow_search_adapts_and_forgets_the_last_position() -> None:
    trader, reference = build(), build()
    slow_offers(trader)
    slow_offers(reference)
    search = trader.negotiator
    assert isinstance(search, SlowMixedSearch) and trader.planner.leaves is None
    medium, game = HeuristicBot(), Game.new(seed=BASE + 3, player_trades=True)
    offers = learned = 0
    while not game.is_over and (offers < 4 or not learned):
        moves = room_moves(game)
        if game.current_player:
            game.step(medium.act(game, moves))
            continue
        # A negotiator that knows nothing from earlier positions, only the same beliefs, must agree.
        reference.negotiator.replies.forget()
        move = trader.act(game, moves)
        assert move == reference.act(game, moves)
        offers += A.OFFER <= move < A.DECLINE
        learned += bool(search.replies.beliefs.hard)
        game.step(move)
    assert offers and learned


@compiled
def test_fair_replies_take_what_helps_and_change_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    fair, hard = build(), build()
    fair_replies(fair)
    assert type(fair.negotiator) is FairReplySearch and fair.negotiator.policy == hard.negotiator.policy
    assert fair.planner.ranker == fair.negotiator.rank
    view = SimpleNamespace(turn_player=1, player=0, visible_vp=(3, 5, 2, 2))
    moves = [A.ACCEPT, A.DECLINE]
    for gain, limit, expected in ((.004, 8, A.ACCEPT), (.002, 8, A.DECLINE), (.5, 5, A.DECLINE)):
        # The owner's large gain must not matter by itself.
        monkeypatch.setattr(offer_mixed, "paired", lambda bot, view, worlds, gain=gain: {1: (gain, .3)})
        fair.negotiator.policy = replace(hard.negotiator.policy, limit=limit)
        assert fair.negotiator.respond(view, moves) == expected
    assert fair.negotiator.respond(view, [A.DECLINE]) == A.DECLINE
    monkeypatch.undo()
    fair.negotiator.policy = hard.negotiator.policy
    for n, (game, legal) in enumerate(positions(BASE + 4)):
        assert fair.act(game, legal) == hard.act(game, legal)
        if n == 12:
            break
