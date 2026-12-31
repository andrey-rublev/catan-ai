from random import Random

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Board, Game, Phase
from catan.engine.board import EDGE_VERTICES
from catan.table.events import Event
from catan.table.tracker import Island, Position, Rejected, Start, Tracker

from .replay import Reporter, cards

NAMES = ["Alex", "Sam", "Priya", "Jo"]


def follow(seed: int, me: int, seats: int = 4, stop: int = 10_000):
    game = Game.new(seats, seed=seed, player_trades=True)
    table = Tracker(Start(island=Island.of(game.state.board), players=NAMES[:seats], me=me))
    reporter, bots = Reporter(game, me), HeuristicBot()
    rng = Random(seed)
    steps = 0
    while not game.is_over and steps < stop:
        moves = game.legal_actions()
        # Mostly sensible play, with some odd moves to reach every rule.
        move = rng.choice(moves) if rng.random() < .08 else bots.act(game, moves)
        event = reporter.step(move)
        steps += 1
        if event:
            table.add(event)
            # When unseen cards decide whether the bank could pay, people count. Hand sizes are public.
            for q in table.uncounted():
                hand = game.state.resources[q]
                table.add(Event(kind="recount", seat=q, **(dict(cards=hand) if q == me else dict(total=sum(hand)))))
            yield game, table, event


@pytest.mark.parametrize("seed,me,seats", [(1, 0, 4), (2, 1, 4), (3, 2, 4), (4, 3, 4), (5, 1, 3), (6, 0, 2), (7, 2, 4), (8, 0, 4)])
def test_whole_games_match_the_engine(seed, me, seats):
    """No rule may refuse a real move, and the truth must always stay among the possible hands."""
    lost = 0
    for game, table, event in follow(seed, me, seats):
        s = game.state
        truth = np.array(s.resources)
        assert table.belief.totals() == truth.sum(1).tolist() or any(s.pending_discards)
        if not any(s.pending_discards) and not table.belief.sampled:
            lost += not (table.belief.hands == truth).all((1, 2)).any()
        assert table.state.owners == s.owners and table.state.roads == s.roads and table.state.buildings == s.buildings
        assert table.state.road_lengths == s.road_lengths and table.state.longest_road == s.longest_road
        assert table.state.largest_army == s.largest_army and table.state.trade_rates == s.trade_rates
        assert game.is_over or table.state.offers == s.offers
        assert len(table.state.dev_deck) == len(s.dev_deck) and table.state.robber == s.robber
        if not any(s.pending_discards):
            assert table.belief.best()[me].tolist() == s.resources[me]
    assert not lost
    assert table.state.turn == s.turn
    assert game.winner is None or table.state.turn_player == game.winner


def test_the_advised_seat_sees_what_the_engine_would_show():
    checked = 0
    for game, table, _ in follow(11, 0):
        s = game.state
        if s.current_player != 0 or s.pending_offer is not None or any(s.pending_discards) or game.is_over:
            continue
        real, seen = s.public_view(0), table.view()
        for name in ("phase", "current_player", "turn_player", "turn", "dice_roll", "robber", "owners", "buildings", "roads",
                     "trade_rates", "resources", "resource_counts", "dev_cards", "bought_this_turn", "dev_counts",
                     "deck_size", "dev_played", "knights", "largest_army", "road_lengths", "longest_road", "visible_vp",
                     "my_vp", "free_roads", "setup_index"):
            assert getattr(real, name) == getattr(seen, name), name
        if not table.belief.sampled and len(set(map(tuple, table.belief.bank))) == 1:
            assert real.bank == seen.bank
        checked += 1
    assert checked > 30


def test_no_rival_card_reaches_the_tracker():
    """Every event the reporter writes about hidden cards leaves them out."""
    for _, table, event in follow(12, 1):
        if event.kind == "buy" and event.seat != 1:
            assert event.card is None
        if event.kind == "robber" and event.victim is not None and event.victim >= 0 and 1 not in (event.seat, event.victim):
            assert event.card is None
    for q in (0, 2, 3):
        assert not any(table.state.dev_cards[q][1:])


def opening(me: int = 0) -> Tracker:
    """A game right after everyone's first two settlements."""
    board = Board.generate(5)
    table = Tracker(Start(island=Island.of(board), players=NAMES, me=me))
    while table.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        kind = "road" if table.state.phase == Phase.SETUP_ROAD else "settlement"
        seat = table.state.current_player
        sites = table.road_sites(seat) if kind == "road" else table.settlement_sites(seat)
        table.add(Event(kind=kind, site=sites[7 * seat % len(sites)]))
    return table


def test_undo_and_redo_restore_everything():
    trail, table = [], None
    for _, table, _ in follow(21, 2, stop=250):
        trail.append((len(table.log), table.view(), table.belief.hands.copy()))
    states = {n: (view, hands) for n, view, hands in trail}
    count = len(table.log)
    final = table.view()
    while table.log:
        if len(table.log) in states:
            view, hands = states[len(table.log)]
            assert table.view() == view and np.array_equal(table.belief.hands, hands)
        table.undo()
    while table.redo():
        pass
    assert len(table.log) == count and table.view() == final


def test_a_roll_by_the_next_player_ends_the_turn():
    table = opening()
    table.add(Event(kind="roll", total=5))
    added = table.add(Event(kind="roll", total=4))
    assert [e.kind for e in added] == ["end", "roll"] and added[0].implied
    assert table.state.turn_player == 1
    table.undo()
    assert table.state.turn_player == 0 and table.state.dice_roll == 5


def test_wrong_events_are_questioned_not_applied():
    table = opening()
    before = table.view()
    with pytest.raises(Rejected) as refused:
        table.add(Event(kind="city", site=table.city_sites(0)[0]))
    assert refused.value.verdict.status == "doubt" and "not rolled" in str(refused.value)
    with pytest.raises(Rejected, match="too close|already has"):
        table.add(Event(kind="settlement", seat=0, site=table.city_sites(1)[0]), force=True)
    with pytest.raises(Rejected) as refused:
        table.add(Event(kind="roll"))
    assert refused.value.verdict.field == "total"
    assert table.view() == before and not table.redo_stack


def test_a_person_can_overrule_the_card_count():
    table = opening()
    table.add(Event(kind="roll", total=2))
    site = table.city_sites(0)[0]
    with pytest.raises(Rejected, match="should not have"):
        table.add(Event(kind="city", site=site))
    table.add(Event(kind="city", site=site), force=True)
    assert table.state.buildings[site] == 2 and table.log[-1].forced
    assert (table.belief.hands >= 0).all()


def test_robber_without_a_seven_suggests_a_knight():
    table = opening()
    for total in (2, 2, 2, 2):
        table.add(Event(kind="roll", total=total))
    table.add(Event(kind="recount", seat=3, cards=cards((2, 1), (3, 1), (4, 1))))
    table.add(Event(kind="buy", seat=3))
    for total in (2, 2, 2, 2):
        table.add(Event(kind="roll", total=total))
    tile = next(t for t in range(19) if t != table.state.robber and not table.victims(t, 3))
    verdict = table.check(Event(kind="robber", tile=tile, source="camera"))
    assert verdict.status == "doubt" and [e.kind for e in verdict.implied] == ["knight"]
    table.add(Event(kind="robber", tile=tile), force=True)
    assert table.state.knights[3] == 1 and table.state.phase == Phase.MAIN


def test_seven_asks_the_advised_seat_for_its_discards():
    table = opening()
    table.add(Event(kind="recount", seat=0, cards=[2, 2, 2, 2, 1]))
    table.add(Event(kind="recount", seat=2, cards=[0, 0, 0, 5, 5]))
    table.add(Event(kind="roll", total=7))
    assert table.now.pending == [4, 0, 5, 0] and table.view().phase == Phase.DISCARD
    tile = next(t for t in range(19) if t != table.state.robber)
    with pytest.raises(Rejected, match="still has to discard 4"):
        table.add(Event(kind="robber", tile=tile), force=True)
    table.add(Event(kind="discard", seat=0, cards=[1, 1, 1, 1, 0]))
    verdict = table.check(Event(kind="robber", tile=tile, victim=-1))
    assert [e.seat for e in verdict.implied] == [2]


def test_hidden_thefts_split_and_builds_resolve_them():
    table = opening()
    table.add(Event(kind="roll", total=2))
    table.add(Event(kind="recount", seat=0, cards=[0] * 5))
    table.add(Event(kind="recount", seat=1, cards=[0] * 5))
    table.add(Event(kind="recount", seat=2, cards=[1, 1, 0, 0, 0]))
    table.add(Event(kind="roll", seat=1, total=7))
    tile = next(t for t in range(19) if t != table.state.robber and 2 in table.victims(t, 1))
    table.add(Event(kind="robber", tile=tile, victim=2))
    assert len(table.belief.hands) == 2 and table.belief.summary(1)["some"][:2] == [.5, .5]
    table.add(Event(kind="recount", seat=1, cards=[1, 0, 0, 0, 0]))
    assert table.belief.best()[2].tolist() == [0, 1, 0, 0, 0]


def test_corrections_replay_and_flag_what_no_longer_fits():
    table = opening()
    first = len(table.log)
    table.add(Event(kind="roll", total=3))
    table.add(Event(kind="roll", total=4))
    table.add(Event(kind="roll", total=6))
    hands = table.belief.best().copy()
    assert table.correct(first, Event(kind="roll", seat=0, total=11)) == []
    assert table.log[first].total == 11 and len(table.log) == first + 5
    table.correct(first, Event(kind="roll", seat=0, total=3))
    assert np.array_equal(table.belief.best(), hands)
    assert table.correct(first, Event(kind="roll", seat=0, total=7)) == [first + 1]
    log = [e.model_dump() for e in table.log]
    with pytest.raises(Rejected, match="no longer fit"):
        table.correct(0, None)
    assert [e.model_dump() for e in table.log] == log


@pytest.mark.parametrize("to", [None, 2])
def test_one_entry_closes_an_offer_that_nobody_took(to):
    table = opening()
    table.add(Event(kind="roll", total=2))
    table.add(Event(kind="recount", seat=1, cards=[2, 0, 0, 0, 0]))
    before = table.belief.totals()
    table.add(Event(kind="offer", seat=1, partner=to, give=cards((0, 1)), take=cards((2, 1))))
    with pytest.raises(Rejected):  # A proposer who is heard saying no hasn't closed it.
        table.add(Event(kind="decline", seat=1, source="voice"))
    table.add(Event(kind="decline", seat=1))
    assert table.now.offer is None and table.belief.totals() == before
    assert table.describe(table.log[-1]) == f"Nobody took {table.names[1]}'s offer"
    assert Tracker.load(table.save()).now.offer is None
    table.undo()
    assert table.now.offer is not None


def test_offers_reach_the_model_in_both_directions():
    table = opening()
    table.add(Event(kind="roll", total=2))
    table.add(Event(kind="roll", total=2))
    table.add(Event(kind="recount", seat=0, cards=[0, 0, 1, 0, 1]))
    table.add(Event(kind="recount", seat=1, cards=[0, 0, 2, 0, 0]))
    table.add(Event(kind="offer", seat=1, give=cards((2, 2)), take=cards((4, 1))))
    view = table.view()
    assert view.current_player == 0 and view.pending_offer is not None and view.turn_player == 1
    table.add(Event(kind="accept", seat=0))
    table.add(Event(kind="trade", seat=1, partner=0, give=cards((2, 2)), take=cards((4, 1))))
    assert table.belief.best()[0].tolist() == [0, 0, 3, 0, 0] and table.now.offer is None
    table.add(Event(kind="offer", seat=1, give=[1, 1, 0, 0, 0], take=cards((4, 1))))
    assert table.offer_code() is None and table.view().pending_offer is None


def test_save_and_load():
    for _, table, _ in follow(31, 0, stop=300):
        pass
    again = Tracker.load(table.save())
    assert again.view() == table.view() and np.array_equal(again.belief.hands, table.belief.hands)


def midgame(**changes) -> Start:
    game = Game.new(4, seed=77)
    bot = HeuristicBot()
    while game.state.turn < 40:
        game.step(bot.act(game, game.legal_actions()))
    s, me = game.state, 1
    data = dict(owners=s.owners, buildings=s.buildings, roads=s.roads, robber=s.robber, counts=[sum(h) for h in s.resources],
                hand=s.resources[me], dev_counts=[sum(c) for c in s.dev_cards], dev_cards=s.dev_cards[me], knights=s.knights,
                dev_played=25 - len(s.dev_deck) - sum(map(sum, s.dev_cards)) - sum(s.knights), bank=s.bank,
                largest_army=s.largest_army, longest_road=s.longest_road, turn_player=s.turn_player, turn=s.turn)
    return Start(island=Island.of(s.board), players=NAMES, me=me, position=Position(**{**data, **changes}))


def test_a_game_can_start_from_a_typed_position():
    table = Tracker(midgame())
    assert table.belief.sampled and table.state.phase == Phase.PRE_ROLL
    seat = table.state.turn_player
    table.add(Event(kind="roll", total=6))
    table.add(Event(kind="roll", total=5))
    assert table.state.turn_player == (seat + 1) % 4
    assert (table.belief.hands.sum(1) <= 19).all()
    loose = Tracker(midgame(bank=None, turn=None))
    assert 10 < loose.state.turn < 80


@pytest.mark.parametrize("changes,message", [
    (dict(hand=[9, 9, 9, 9, 9]), "do not match"),
    (dict(owners=[0] * 54, buildings=[1] * 54), "one road apart"),
    (dict(bank=[19] * 5), "19 cards"),
    (dict(knights=[14, 9, 0, 0]), "more development cards"),
    (dict(roads=[0] * 72), "more than 15 roads"),
])
def test_impossible_positions_are_explained(changes, message):
    with pytest.raises(ValueError, match=message):
        midgame(**changes)


def test_the_island_accepts_other_sets_with_a_warning():
    island = Island.of(Board.generate(3))
    assert island.warnings() == []
    odd = island.model_copy(update=dict(resources=[r if r != 4 else 0 for r in island.resources]))
    assert any("wood" in w for w in odd.warnings())
    with pytest.raises(ValueError, match="separate coast"):
        Island(**{**island.model_dump(), "harbor_edges": [island.harbor_edges[0]] * 9})
    moved = Island(**{**island.model_dump(), "harbor_edges": [int(e) for e in _shifted()]})
    port = moved.board().vertex_harbor
    assert all(port[v] == h for e, h in zip(moved.harbor_edges, moved.harbors) for v in EDGE_VERTICES[e])


def _shifted():
    from catan.engine.board import COAST
    return [COAST[i] for i in (5, 8, 12, 15, 18, 22, 25, 28, 2)]


def test_a_seven_that_was_none_takes_the_robber_with_it():
    for _, table, event in follow(9, 0):
        if event.kind == "robber" and table.log[-2].kind == "roll":
            break
    where = len(table.log) - 2
    before = table._before[where].state.robber
    assert table.correct(where, Event(kind="roll", seat=table.log[where].seat, total=6)) == []
    assert table.log[-1].total == 6 and table.state.robber == before
