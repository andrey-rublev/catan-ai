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
