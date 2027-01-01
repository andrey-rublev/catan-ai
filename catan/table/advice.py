"""Best moves and win chances for the advised seat, from Catan AI's own AI.

Only the seat's ``PublicView`` and the tracker's belief reach the model. Nothing else about rivals exists here.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from functools import lru_cache
import logging
from random import Random
from threading import Lock

import numpy as np

from catan.engine import Game, Phase, PublicView, actions, bundle, decode
from catan.rl.search import determinize
from catan.server import coach
from catan.server.policies import Policy, candidates
from catan.server.views import action_data

from .events import RESOURCES, Event
from .tracker import Tracker

WORLDS = 32  # Hidden worlds behind each win chance.
SAMPLES = 40  # Played-out worlds behind each suggested move.
_busy = Lock()  # One analysis at a time. The model uses every core it can get.


def _files() -> tuple:
    return tuple((str(p), p.stat().st_mtime_ns) for p in candidates())


@lru_cache(maxsize=3)
def _load(files: tuple, seats: int) -> Policy:
    return Policy("expert", None, trades=True, seats=seats)


def policy(seats: int) -> Policy:
    """Expert, which plays with empty seats at smaller tables (docs/small_tables.md)."""
    return _load(_files(), seats)


def _worlds(tracker: Tracker, rng: Random) -> list[np.ndarray]:
    belief = tracker.belief
    return rng.choices(list(belief.hands), belief.weights.tolist(), k=WORLDS)


def dealer(tracker: Tracker) -> coach.Deal:
    """Sample rivals' hands from the counted cards instead of from the bank alone."""
    hands, weights = tracker.belief.hands, tracker.belief.weights

    def deal(view: PublicView, rng: Random) -> Game:
        world = determinize(replace(view, pending_offer=None, accepted=()), rng)
        s = world.state
        s.player_trades, s.offers, s.pending_offer = view.player_trades, view.offers, view.pending_offer
        s.accepted, s.last_trade = view.accepted, view.last_trade
        fits = (hands[:, view.player] == view.resources).all(1) & (hands.sum(2) == view.resource_counts).all(1)
        if view.pending_offer is not None:
            # Whoever offered or accepted cards presumably holds them.
            _, give, take = decode(view.pending_offer)
            honest = fits.copy()
            for seat in (view.turn_player, *view.accepted):
                r, count = bundle(give if seat == view.turn_player else take)
                honest &= hands[:, seat, r] >= count
            fits = honest if honest.any() else fits
        if fits.any():
            row = rng.choices(np.flatnonzero(fits).tolist(), weights[fits].tolist())[0]
            s.resources = hands[row].tolist()
            s.bank = (19 - hands[row].sum(0)).tolist()
        return Game(s)

    return deal


def chances(tracker: Tracker, model: Policy, change: Callable | None = None) -> tuple[list[float] | None, float]:
    """Every seat's chance to win, averaged over the possible hands and scaled to add up to one. Also the scale.

    ``change`` alters the cards on hands first.
    """
    s = tracker.state
    if tracker.over:
        return [float(q == s.winner) for q in range(len(tracker.names))], 1.
    if model.kind not in ("neural", "expert"):
        return None, 1.
    views = [tracker.view(q, change(hands) if change else hands) for hands in _worlds(tracker, Random(len(tracker.log)))
             for q in range(len(tracker.names))]
    values = coach.network(model, views)[1].reshape(WORLDS, -1).mean(0).clip(1e-4)
    scale = 1 / float(values.sum())
    return [round(float(x) * scale, 4) for x in values], scale


def _mixed(tracker: Tracker, model: Policy, now: list[float]) -> list[dict]:
    """Accept or decline an offer of several kinds of cards, which the search has no word for: compare the chances to win."""
    offer, me = tracker.now.offer, tracker.me
    take, give = np.array(offer.give), np.array(offer.take)  # As the advised seat sees it.
    chance = dict(DECLINE=now[me])
    if (tracker.belief.best()[me] >= give).all():
        def swap(hands: np.ndarray) -> np.ndarray:
            after = hands.copy()
            after[me] += take - give
            after[offer.seat] = np.maximum(0, after[offer.seat] - take) + give
            return after
        after, _ = chances(tracker, model, swap)
        chance["ACCEPT"] = after[me]
    labels = dict(ACCEPT="Accept the offer", DECLINE="Decline the offer")
    reasons = dict(ACCEPT="The cards you get help you more than they help the others.",
                   DECLINE="Keep your cards and avoid helping the proposer.")
    ranked = sorted(chance, key=chance.get, reverse=True)
    return [dict(id=getattr(actions, kind), kind=kind, a=-1, b=-1, label=labels[kind], reason="You do not have these cards." if len(ranked) == 1 else reasons[kind] if i == 0 else "",
                 chance=round(chance[kind], 4) if len(ranked) > 1 else None, event=dict(kind=kind.lower(), seat=me))
            for i, kind in enumerate(ranked)]


def _usable(view: PublicView) -> PublicView:
    """The search derives hands from the second settlements until the first roll. A recount can contradict them."""
    if view.turn == 1 and not view.dice_roll:
        try:
            coach.sample(view, Random(0))
        except (IndexError, ValueError):
            return replace(view, turn=2)
    return view


def _words(tracker: Tracker, move: int, label: str) -> str:
    """Say where things go with the numbers printed on the board."""
    kind, a, b = decode(move)
    match kind.name:
        case "BUILD_ROAD":
            return "Build a road at " + tracker.spot(tracker.board.edge_vertices[a])
        case "BUILD_SETTLEMENT":
            return "Build a settlement at " + tracker.spot((a,))
        case "BUILD_CITY":
            return "Build a city at " + tracker.spot((a,))
        case "MOVE_ROBBER":
            return f"Move the robber to {tracker.place(a)}" + (f" and steal from {tracker.names[b]}" if b >= 0 else "")
        case "CONFIRM":
            return f"Trade with {tracker.names[a]}"
        case "ROLL":
            return "Roll the dice"
        case "PLAY_MONOPOLY":
            return f"Play monopoly on {RESOURCES[a]}"
    return label


def _refused(view: PublicView, move: int) -> bool:
    """Whether nobody took this offer earlier in the turn, or one that asked for no more and gave no less."""
    kind, give, take = decode(move)
    if kind.name != "OFFER":
        return False
    (g, n), (t, m) = bundle(give), bundle(take)
    for code in view.offers:
        _, give, take = decode(code)
        (g2, n2), (t2, m2) = bundle(give), bundle(take)
        if (g, t) == (g2, t2) and n <= n2 and m >= m2:
            return True
    return False


def _event(tracker: Tracker, move: int) -> Event | None:
    """The entry that records a suggested move once somebody has carried it out."""
    kind, a, b = decode(move)
    seat = tracker.me

    def cards(*pairs: tuple[int, int]) -> list[int]:
        out = [0] * 5
        for r, n in pairs:
            out[r] += n
        return out

    match kind.name:
        case "BUILD_ROAD" | "BUILD_SETTLEMENT" | "BUILD_CITY":
            return Event(kind=kind.name[6:].lower(), seat=seat, site=a)
        case "BUY_DEV":
            return Event(kind="buy", seat=seat)
        case "PLAY_KNIGHT":
            return Event(kind="knight", seat=seat)
        case "PLAY_ROAD_BUILDING":
            return Event(kind="road_building", seat=seat)
        case "PLAY_YEAR_OF_PLENTY":
            return Event(kind="plenty", seat=seat, cards=cards((a, 1), *([(b, 1)] if b >= 0 else [])))
        case "PLAY_MONOPOLY":
            return Event(kind="monopoly", seat=seat, resource=a)
        case "MOVE_ROBBER":
            return Event(kind="robber", seat=seat, tile=a, victim=b)
        case "TRADE":
            return Event(kind="bank", seat=seat, give=cards((a, tracker.state.trade_rates[seat][a])), take=cards((b, 1)))
        case "OFFER":
            return Event(kind="offer", seat=seat, give=cards(bundle(a)), take=cards(bundle(b)))
        case "ACCEPT" | "DECLINE":
            return Event(kind=kind.name.lower(), seat=seat)
        case "CONFIRM":
            offer = tracker.now.offer
            return offer and Event(kind="trade", seat=offer.seat, partner=a, give=offer.give, take=offer.take)
        case "END_TURN":
            return Event(kind="end", seat=seat)
    return None  # The dice, and single discarded cards.


def waiting(tracker: Tracker) -> str | None:
    """Why there is no move to suggest right now."""
    s, me = tracker.state, tracker.me
    if tracker.over:
        return f"{tracker.names[s.winner]} won" if s.winner is not None else "The game is over"
    if tracker.now.pending[me]:
        return None
    if s.phase == Phase.DISCARD:
        return "Waiting for the others to discard"
    if tracker.now.offer and tracker.offer_code() is None:
        offer = tracker.now.offer
        if me in (offer.seat, offer.to, s.turn_player) or offer.to is None:
            return "I can only judge swaps of one or two cards of one kind for another"
    if tracker.view().current_player != me:
        return f"{tracker.names[s.current_player]} is playing"
    return None


def _unanswered(tracker: Tracker) -> bool:
    """Whether the advised seat waits for an answer to its own offer."""
    offer = tracker.now.offer
    return (offer is not None and offer.seat == tracker.me == tracker.state.turn_player and tracker.state.phase == Phase.MAIN
            and not any(offer.replies.values()))


def _moved_on(tracker: Tracker) -> Tracker:
    after = copy(tracker)
    after.now = tracker.now.copy()
    after.now.offer = None
    return after


def advise(tracker: Tracker, model: Policy | None = None) -> dict:
    """Win chances always, moves when the advised seat has a decision."""
    if _unanswered(tracker):  # Only waiting is left to do, so show what comes next if nobody takes it.
        return dict(advise(_moved_on(tracker), model), note="If nobody takes your offer:")
    with _busy:
        model = model or policy(len(tracker.names))
        name = {"expert": "Expert", "neural": "Hard"}.get(model.kind, "Medium")
        out = dict(source=name, chances=None, moves=[], note=waiting(tracker))
        scale = 1.
        try:
            out["chances"], scale = chances(tracker, model)
        except Exception:
            logging.exception("No win chances for this position")
        offer = tracker.now.offer
        if (out["note"] and offer and offer.seat != tracker.me and offer.to in (None, tracker.me) and any(offer.give) and any(offer.take)
                and tracker.offer_code() is None and tracker.state.phase == Phase.MAIN and out["chances"]):
            return dict(out, note=None, moves=_mixed(tracker, model, out["chances"]))
        if out["note"]:
            return out
        view = _usable(tracker.view())
        deal = dealer(tracker)
        legal = [i for i in deal(view, Random(0)).legal_actions() if not _refused(view, i)]
        if not legal:
            return dict(out, note="No move is possible")
        if len(legal) == 1:
            picks = [(legal[0], None)]
        elif model.kind in ("neural", "expert"):
            try:
                picks = coach.compare(model, view, legal, deal, samples=SAMPLES)
                if len(tracker.names) < 4:
                    scale = 1.  # Already scaled to all seats.
            except Exception:
                logging.exception("Expert could not analyse this position")
                picks, model = [], Policy("heuristic", None, trades=True)
                out["source"] = "Medium"
        if len(legal) > 1 and model.kind not in ("neural", "expert"):
            picks = [(m["id"], None) for m in coach.suggest(view, legal, model)["candidates"]]
        for move, chance in picks:
            if len(legal) == 1:
                chance = None  # A forced move has nothing to compare.
            data = action_data(move, view)
            data.update(label=_words(tracker, move, data["label"]), chance=chance and min(1., round(chance * scale, 4)),
                        reason=coach.reason(view, move))
            event = _event(tracker, move)
            data["event"] = event and event.model_dump(exclude_defaults=True)
            out["moves"].append(data)
        return out


def _keep(moves: list[dict]) -> None:
    for move in moves:
        if move["kind"] == "END_TURN":
            move.update(label="Keep your cards", reason="Nothing you can do with them now is worth it.")


def for_table(tracker: Tracker, model: Policy | None = None) -> dict:
    """Advice for a real table. While others play, a plan for the advised seat's next turn with the cards it holds now."""
    out, s = advise(tracker, model), tracker.state
    if out["moves"] or tracker.over or s.turn_player == tracker.me or s.phase not in (Phase.PRE_ROLL, Phase.MAIN):
        return out
    after = _moved_on(tracker)
    t = after.state
    t.turn_player = t.current_player = tracker.me
    t.phase, t.offers, t.dev_played, t.bought_this_turn = Phase.MAIN, (), False, [0] * 5
    t.dice_roll = t.dice_roll or 6
    plan = advise(after, model)
    if not plan["moves"]:
        return out
    _keep(plan["moves"])
    for move in plan["moves"]:
        move["event"] = None  # It is not their turn, so nothing can be recorded yet.
    return dict(plan, chances=out["chances"], note=f"{tracker.names[s.turn_player]} is playing. Your plan with the cards you have now:")


def for_screen(sight) -> dict:
    """The three best moves for what the screen coach saw. While others play, a plan for the viewer's next turn."""
    result = advise(sight.tracker)
    ahead = None if result["moves"] else sight.ahead()
    if ahead:  # Win chances stay those of the real turn.
        result = dict(advise(ahead), chances=result["chances"])
        _keep(result["moves"])
    if sight.asking and result["moves"] and ahead is None:
        result = dict(result, note="If nobody takes your offer:")
    return dict(result, moves=result["moves"][:3], key=sight.key, ahead=ahead is not None)
