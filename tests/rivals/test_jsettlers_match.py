"""The JSettlers connection without JSettlers: our own games written the way its server describes them."""
import importlib.util
from pathlib import Path
import random

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.engine.board import EDGE_VERTICES, GENERIC, TILE_VERTICES

SPEC = importlib.util.spec_from_file_location("jsettlers_match", Path(__file__).parents[2] / "tools/rivals/jsettlers_match.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
STATES = {Phase.PRE_ROLL: M.ROLL, Phase.MAIN: M.PLAY, Phase.ROBBER: M.ROBBER, Phase.DISCARD: M.DISCARDS}
KINDS = {v: k for k, v in M.OURS.items()}


def describe(game: Game, first: int, names: dict) -> dict:
    """What RivalServer writes, with seats turned by `first` and every place under another number."""
    s, me = game.state, game.state.current_player
    pn = lambda seat: -1 if seat is None else (seat + first) % 4
    node, edge, hexagon = names["node"], names["edge"], names["hex"]
    order = lambda values: [values[M.THEIRS_ORDER[i]] for i in range(5)]
    players = [None] * 4
    for i in range(4):
        players[pn(i)] = dict(
            cards=sum(s.resources[i]), dev=sum(s.dev_cards[i]), knights=s.knights[i], length=s.road_lengths[i],
            roads=[edge[e] for e, p in enumerate(s.roads) if p == i],
            settlements=[node[v] for v, p in enumerate(s.owners) if p == i and s.buildings[v] == 1],
            cities=[node[v] for v, p in enumerate(s.owners) if p == i and s.buildings[v] == 2],
            discard=s.pending_discards[i] > 0)
    if s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        state = (M.S1A, M.S1B, M.S2A, M.S2B)[2 * (s.setup_index >= 4) + (s.phase == Phase.SETUP_ROAD)]
    elif s.phase == Phase.FREE_ROAD:
        state = M.FREE1 if s.free_roads == 2 else M.FREE2
    else:
        state = STATES[s.phase]
    rich = game.clone()  # what could be built with every card in hand
    rich.state.resources[me] = [9] * 5
    may = rich.legal_actions() if s.phase == Phase.MAIN else game.legal_actions()
    return dict(
        us=pn(me), first=first, current=pn(s.turn_player), state=state, turn=s.turn, setup_turns=0, rolled=s.dice_roll > 0,
        robber=hexagon[s.robber],
        hexes=[[hexagon[t], KINDS[s.board.resources[t]], s.board.numbers[t], [node[v] for v in TILE_VERTICES[t]]] for t in range(19)],
        edges=[[edge[e], node[a], node[b]] for e, (a, b) in enumerate(EDGE_VERTICES)],
        ports=[[node[v], 0 if k == GENERIC else KINDS[k]] for v, k in enumerate(s.board.vertex_harbor) if k != -1],
        players=players, hand=order(s.resources[me]), held=order([19 - b for b in s.bank]), dev=list(s.dev_cards[me]),
        fresh=s.bought_this_turn[:4], deck=len(s.dev_deck), played=s.dev_played, longest=pn(s.longest_road),
        largest=pn(s.largest_army), last=node[s.setup_vertex] if s.setup_vertex >= 0 else 0,
        road_sites=[edge[m - A.ROAD] for m in may if A.ROAD <= m < A.SETTLEMENT],
        sites=[node[m - A.SETTLEMENT] for m in may if A.SETTLEMENT <= m < A.CITY])


M.THEIRS_ORDER = [M.OURS[i] for i in range(1, 6)]


@pytest.mark.parametrize("seed", range(3))
def test_whole_games_survive_the_round_trip(seed):
    rng, bot, first = random.Random(seed), HeuristicBot(), seed + 1
    names = {k: dict(enumerate(rng.sample(range(1000), n))) for k, n in (("node", 54), ("edge", 72), ("hex", 19))}
    game, island, seen = Game.new(seed=seed), None, set()
    while not game.is_over and game.state.turn < 150:
        here = game.state
        if here.phase == Phase.DISCARD and here.pending_discards[here.current_player] != sum(here.resources[here.current_player]) // 2:
            game.step(bot.act(game, game.legal_actions()))  # that server takes all discarded cards at once
            continue
        q = describe(game, first, names)
        if island is None:
            island = M.Layout(q)
            # The island may come back turned or mirrored, but always with the same neighbours.
            assert sorted(island.vertex.values()) == list(range(54)) and sorted(island.edge.values()) == list(range(72))
        theirs, s = M.position(q, island), game.state
        t = theirs.state
        me = s.current_player
        seen.add(s.phase)
        assert (t.phase, t.current_player, t.turn_player) == (s.phase, me, s.turn_player)
        assert t.resources[me] == s.resources[me] and list(map(sum, t.resources)) == list(map(sum, s.resources))
        assert all(t.resources[i][1:] == [0] * 4 and t.dev_cards[i][1:] == [0] * 4 for i in range(4) if i != me)  # never known
        assert t.trade_rates == s.trade_rates and t.bank == s.bank and t.pending_discards == s.pending_discards
        assert [t.visible_vp(i) for i in range(4)] == [s.visible_vp(i) for i in range(4)]
        ours = game.legal_actions()
        turned = {A.ROAD + island.edge[names["edge"][m - A.ROAD]] if A.ROAD <= m < A.SETTLEMENT else
                  A.SETTLEMENT + island.vertex[names["node"][m - A.SETTLEMENT]] if A.SETTLEMENT <= m < A.CITY else
                  A.CITY + island.vertex[names["node"][m - A.CITY]] if A.CITY <= m < A.DISCARD else
                  A.encode(A.Action(A.ActionType.MOVE_ROBBER, island.tile[names["hex"][A.decode(m).a]], A.decode(m).b))
                  if A.ROBBER <= m < A.SINGLE_PLENTY else m for m in ours}
        assert set(theirs.legal_actions()) == turned
        reply = M.answer(q, island, bot)
        assert reply.split()[0] in {"roll", "end", "buy", "knight", "roads", "monopoly", "plenty", "road", "settlement", "city",
                                    "discard", "robber", "trade"}
        game.step(ours[0] if len(ours) == 1 else bot.act(game, ours))
    assert {Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD, Phase.PRE_ROLL, Phase.MAIN, Phase.ROBBER, Phase.DISCARD} <= seen


def test_more_cards_out_than_a_real_bank_has():
    names = {k: dict(enumerate(range(100, 100 + n))) for k, n in (("node", 54), ("edge", 72), ("hex", 19))}
    game = Game.new(seed=3)
    q = describe(game, 0, names)
    q["held"], q["hand"] = [22, 3, 4, 0, 5], [6, 1, 0, 0, 0]
    for p, n in zip(q["players"], (7, 9, 9, 9)):
        p["cards"] = n
    s = M.position(q, M.Layout(q)).state
    assert min(s.bank) >= 0 and sum(s.bank) + sum(map(sum, s.resources)) == 95


class Spy:
    """Takes every offer it may and remembers what it was shown."""

    def act(self, game, moves):
        self.game = game
        return A.ACCEPT if A.ACCEPT in moves else moves[0]


def offered(give, get, hand):
    """Seat 2 is on turn and offers seat 0, who is player 1 at the table, the given cards."""
    names = {k: dict(enumerate(range(100, 100 + n))) for k, n in (("node", 54), ("edge", 72), ("hex", 19))}
    game = Game.new(seed=5)
    bot = HeuristicBot()
    while game.state.phase != Phase.MAIN:
        game.step(bot.act(game, game.legal_actions()))
    s = game.state
    s.current_player, s.turn_player, s.turn = 0, 2, 20
    s.resources, s.bank = [hand, [0] * 5, [2] * 5, [0] * 5], [17 - n for n in hand]
    q = describe(game, 1, names)
    q.update(offer=[give, get])
    return q, M.Layout(q)


def test_a_rivals_offer_reaches_our_ai_the_right_way_round():
    # Two ore (their second kind) for one wood (their fifth), which are 4 and 0 in our order.
    q, island = offered([0, 2, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0])
    spy, tally = Spy(), {}
    assert M.answer(q, island, spy, True, tally) == "accept 3"
    s = spy.game.state
    _, give, want = A.decode(s.pending_offer)
    assert (s.current_player, s.turn_player, s.phase) == (0, 2, Phase.MAIN)
    assert A.bundle(give) == (4, 2) and A.bundle(want) == (0, 1)
    assert tally == {"asked": 1, "took": 1}


@pytest.mark.parametrize("give, get, hand", [
    ([0, 2, 0, 0, 0], [0, 0, 0, 0, 1], [0, 3, 0, 0, 0]),  # we lack the wood
    ([1, 1, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]),  # two kinds at once, which our AI has no words for
    ([0, 3, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]),  # three cards
])
def test_offers_that_are_declined_unseen(give, get, hand):
    q, island = offered(give, get, hand)
    assert M.answer(q, island, Spy(), True) == "decline"


def test_our_own_offers_are_named_in_their_cards():
    q, island = offered([0] * 5, [0] * 5, [2, 0, 0, 0, 0])
    del q["offer"]
    q.update(current=q["us"], offers=[])
    move = A.encode(A.Action(A.ActionType.OFFER, 0 + 5, 4))  # two wood for one ore

    class Offers:
        def act(self, game, moves):
            assert move in moves
            return move

    assert M.answer(q, island, Offers(), True) == "offer 2 5 1 2"
    assert q["made"] == move
    q["turn"] = 12  # the first three rounds are for building, as in our app
    assert M.answer(q, island, Offers(), True) == "end"
