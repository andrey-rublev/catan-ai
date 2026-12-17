"""Seat-only synthetic snapshots for a complete offline game on a recorded layout."""
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from catan.bots import HeuristicBot
from catan.bridge import colonist as site
from catan.bridge.runtime import Options, Player
from catan.engine import Game, PublicView, State
from catan.server.policies import checkpoint

pytest.importorskip("msgpack")


def frame(v: PublicView, layout: site.Layout, board: dict, spent: list[int]) -> str:
    colors = (2, 4, 1, 3)

    def hand(counts: tuple, codes: tuple) -> list[int]:
        return [card for n, card in zip(counts, codes) for _ in range(n)]

    for vertex, owner in enumerate(v.owners):
        if owner != -1:
            board["tileCornerStates"][str(layout.corners[vertex])].update(
                owner=colors[owner], buildingType=v.buildings[vertex])
    for edge, owner in enumerate(v.roads):
        if owner != -1:
            board["tileEdgeStates"][str(layout.edges[edge])]["owner"] = colors[owner]
    players, dev = {}, {}
    for p, color in enumerate(colors):
        cards = hand(v.resources, (1, 2, 3, 4, 5)) if p == v.player else [0] * v.resource_counts[p]
        players[color] = dict(
            bankTradeRatiosState=dict(enumerate(v.trade_rates[p], 1)), cardDiscardLimit=7,
            resourceCards=dict(cards=cards), victoryPointsState={2: v.longest_road == p, 3: v.largest_army == p})
        private = hand(v.dev_cards, site.DEV) if p == v.player else [10]*v.dev_counts[p]
        used = [11]*v.knights[p] + (spent if p == v.player else [])
        dev[color] = dict(developmentCards=dict(cards=private), developmentCardsUsed=used)
    code = (1, 3, 0, 28, 25, 0, 32-v.free_roads)[v.phase]
    state = dict(mapState=board, playerStates=players,
                 bankState=dict(resourceCards=dict(enumerate(v.bank, 1))),
                 diceState=dict(diceThrown=bool(v.dice_roll), dice1=v.dice_roll//2, dice2=(v.dice_roll+1)//2),
                 mechanicRobberState=dict(locationTileIndex=layout.tiles[v.robber]),
                 mechanicDevelopmentCardsState=dict(players=dev, bankDevelopmentCards=dict(cards=[10]*v.deck_size)),
                 currentState=dict(currentTurnPlayerColor=colors[v.turn_player], actionState=code,
                                   completedTurns=v.turn+7 if v.turn else v.setup_index))
    return json.dumps(dict(data=dict(type=4, payload=dict(playerColor=colors[v.player], playOrder=colors,
                                                         gameState=state))))


def test_checkpoint_match() -> None:
    pytest.importorskip("torch")
    try:
        path = checkpoint(None)
    except ValueError:
        pytest.skip("No local best checkpoint")
    board = json.loads((Path(__file__).parent/"fixtures/board.json").read_text())["gameState"]["mapState"]
    layout = site.Layout.read(board)
    game = Game(State(layout.board, 4, Random(123), 500))
    agent = Player(Options(name="Test", room="ABCD", private=True, delay=0))
    client = SimpleNamespace(feed=site.ColonistState())
    opponent = HeuristicBot()
    decisions = 0
    spent = []
    while not game.is_over:
        expected = game.state.public_view(0)
        client.feed.receive(frame(expected, layout, board, spent))
        if game.current_player:
            game.step(opponent.act(game, game.legal_actions()))
            continue
        observed = client.feed.view()
        assert observed.phase == expected.phase and observed.my_vp == expected.my_vp
        assert observed.resources == expected.resources and observed.board == expected.board
        assert observed.bought_this_turn == expected.bought_this_turn
        assert observed.dev_played == expected.dev_played
        plan = agent.choose(client, observed)
        assert agent.policy.kind == "neural"
        for action in plan.ids:
            game.step(action)
        if plan.calls[0].method == "clickedDevelopmentCard" and plan.calls[0].args[0] != 11:
            spent.append(plan.calls[0].args[0])
        decisions += 1
        if not game.is_over:
            assert site.confirmed(observed, game.state.public_view(0), plan.ids)
    print(path.parent.name, "winner", game.winner, "turn", game.state.turn, "AI choices", decisions)
    assert decisions > 3
