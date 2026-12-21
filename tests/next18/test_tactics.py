"""Task 18 planner checks on engine positions without requiring model files."""
from dataclasses import replace
from random import Random

import pytest

from catan.engine import DevCard, Game, Phase, State, actions as A, longest_road_length
from catan.rl import endgame
from catan.rl.balanced_opening import ENDGAME
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, determinize
from catan.rl.serving import SEARCH2


def position() -> State:
    s = Game.new(seed=1234).state
    s.phase, s.turn, s.setup_index, s.dice_roll = Phase.MAIN, 41, 8, 6
    return s


def hand(s: State, p: int, *cards: int) -> None:
    s.resources[p] = list(cards)
    s.bank = [19 - sum(column) for column in zip(*s.resources)]


def sites(s: State, p: int, cities: list[int], villages: list[int]) -> None:
    for v in cities + villages:
        s.owners[v], s.buildings[v] = p, 2 if v in cities else 1


def card(s: State, p: int, kind: DevCard) -> None:
    s.dev_deck.remove(kind)
    s.dev_cards[p][kind] += 1


def finish(game: Game, length: int) -> tuple[int, ...]:
    p = game.current_player
    view = game.state.public_view(p)
    stream = game.state.rng.getstate()
    line = endgame.winning_line(view, game.legal_actions())
    assert len(line) == length
    # No network available. A fallback to the pruned planner would fail.
    bot = SearchBot({}, ENDGAME)
    for i, expected in enumerate(line):
        move = bot.act(game, game.legal_actions())
        assert move == expected
        if i == 0:
            assert game.state.public_view(p) == view
            assert game.state.rng.getstate() == stream
        game.step(move)
    assert game.winner == p
    return line


def test_turn_50_road_bridge() -> None:
    # Relevant board and hand from 8,316,002,004. A seven-edge tie is insufficient.
    s = Game.new(seed=8_316_002_004).state
    s.current_player = s.turn_player = 1
    s.phase, s.turn, s.setup_index, s.dice_roll = Phase.MAIN, 50, 8, 6
    sites(s, 0, [24, 45], [46])
    sites(s, 1, [8, 9, 25], [37])
    sites(s, 2, [36, 39], [22, 33, 47])
    sites(s, 3, [23, 35], [])
    for p, edges in enumerate(((28, 58, 59, 60), (13, 14, 30, 37, 38, 47, 48),
                               (24, 34, 40, 41, 45, 50, 55, 62, 66), (25, 26, 35, 42, 44, 51, 57))):
        for edge in edges:
            s.roads[edge] = p
        s.road_lengths[p] = longest_road_length(s, p)
    s.longest_road = 2
    card(s, 1, DevCard.VICTORY_POINT)
    hand(s, 1, 2, 1, 0, 4, 2)
    assert s.road_lengths == [3, 5, 7, 4]
    assert set(finish(Game(s), 3)) == {20, 26, 223}
    assert s.longest_road == 1


@pytest.mark.parametrize("rate", [2, 3, 4])
def test_city_by_trade(rate: int) -> None:
    s = position()
    sites(s, 0, [21, 23, 25], [27])
    for _ in range(2):
        card(s, 0, DevCard.VICTORY_POINT)
    hand(s, 0, rate, 0, 0, 2, 2)
    s.trade_rates[0][0] = rate
    trade, upgrade = finish(Game(s), 2)
    assert A.decode(trade) == (A.K.TRADE, 0, 4)
    assert upgrade == A.CITY + 27


def test_four_actions_with_three_harbor_trades() -> None:
    s = position()
    sites(s, 0, [21, 23, 25], [27, 29, 31])
    hand(s, 0, 0, 0, 6, 2, 0)
    s.trade_rates[0][2] = 2
    line = finish(Game(s), 4)
    assert all(A.decode(m) == (A.K.TRADE, 2, 4) for m in line[:3])


def test_army_before_roll_and_after_city() -> None:
    s = position()
    sites(s, 0, [21, 23, 25], [27])
    for _ in range(2):
        s.dev_deck.remove(DevCard.KNIGHT)
        s.knights[0] += 1
    card(s, 0, DevCard.KNIGHT)
    hand(s, 0, 0, 0, 0, 2, 3)
    assert finish(Game(s.clone()), 2) == (A.CITY + 27, A.KNIGHT)
    s.phase, s.dice_roll = Phase.PRE_ROLL, 0
    card(s, 0, DevCard.VICTORY_POINT)
    assert finish(Game(s), 1) == (A.KNIGHT,)
    assert s.largest_army == 0


def test_road_building_before_roll() -> None:
    s = position()
    sites(s, 0, [3, 21, 23, 25], [])
    s.phase, s.dice_roll = Phase.PRE_ROLL, 0
    s.roads[:3] = [0] * 3
    s.road_lengths[0] = 3
    card(s, 0, DevCard.ROAD_BUILDING)
    assert finish(Game(s), 3)[0] == A.ROAD_BUILDING
    assert s.longest_road == 0


@pytest.mark.parametrize("dev", [DevCard.YEAR_OF_PLENTY, DevCard.MONOPOLY])
def test_resource_card_is_public(dev: DevCard) -> None:
    s = position()
    sites(s, 0, [21, 23, 25], [27, 29, 31])
    hand(s, 0, 0, 0, 0, 2, 1)
    hand(s, 1, 0, 0, 0, 0, 2)
    hand(s, 2, 0, 1, 1, 1, 0)
    card(s, 0, dev)
    view = s.public_view(0)
    twin = determinize(view, Random(10))
    assert twin.state.resources != s.resources
    assert finish(Game(s), 2) == finish(twin, 2)


def test_no_draw_theft_or_new_card_as_proof() -> None:
    s = position()
    sites(s, 0, [21, 23, 25], [27, 29, 31])
    hand(s, 0, 0, 0, 1, 2, 2)
    hand(s, 1, 0, 0, 0, 0, 1)
    card(s, 0, DevCard.KNIGHT)
    card(s, 0, DevCard.YEAR_OF_PLENTY)
    s.bought_this_turn[DevCard.YEAR_OF_PLENTY] = 1
    moves = Game(s).legal_actions()
    assert A.BUY_DEV in moves and A.KNIGHT in moves
    assert not endgame.winning_line(s.public_view(0), moves)


def test_defend_only_bridge_and_prioritize_own_win() -> None:
    s = position()
    sites(s, 1, [21, 23, 25, 27], [])
    s.roads[:4] = [1] * 4
    s.roads[10] = 0
    s.road_lengths[:2] = [1, 4]
    hand(s, 0, 1, 1, 0, 2, 3)
    hand(s, 1, 1, 1, 0, 0, 0)
    # Two open ends. Taking just one does not prevent a fifth road.
    assert endgame.tactic(s.public_view(0), Game(s).legal_actions()) is None
    sites(s, 0, [], [5])
    assert endgame.tactic(s.public_view(0), Game(s).legal_actions()) == A.ROAD + 6
    sites(s, 0, [30, 32, 34], [36, 38])
    assert finish(Game(s), 1)[0] >= A.CITY


def test_cut_leader_and_steal() -> None:
    s = position()
    sites(s, 1, [21, 23, 25], [])
    sites(s, 2, [38, 40], [])
    hand(s, 0, 1, 1, 1, 1, 0)
    for p in (1, 2):
        hand(s, p, 0, 0, 0, 1, 0)
    s.roads[:5] = [1] * 5
    s.roads[7] = 0
    s.road_lengths[:2] = [1, 5]
    s.longest_road = 1
    game = Game(s)
    assert endgame.tactic(s.public_view(0), game.legal_actions()) == A.SETTLEMENT + 4
    s.phase = Phase.ROBBER
    move = endgame.tactic(s.public_view(0), Game(s).legal_actions())
    assert A.decode(move).b == 1


def test_budget_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert replace(ENDGAME, endgame=False) == SEARCH2["forecast"]
    s = position()
    sites(s, 0, [21, 23, 25], [27])
    hand(s, 0, 4, 1, 0, 4, 1)
    game = Game(s)
    moves = game.legal_actions()
    monkeypatch.setattr(endgame, "MAX_STEPS", 1)
    calls = []
    step = Game.step

    def count(g: Game, m: int) -> None:
        calls.append(m)
        step(g, m)

    monkeypatch.setattr(Game, "step", count)
    assert not endgame.winning_line(s.public_view(0), moves)
    assert len(calls) == 1
    weights = PolicyValue(8).cpu_weights()
    assert (SearchBot(weights, ENDGAME).act(game, moves)
            == SearchBot(weights, SEARCH2["forecast"]).act(game, moves))
