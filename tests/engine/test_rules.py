import pytest

from catan.engine import Action, ActionType as K, DevCard as D, Game, Phase, decode, encode


def position(phase=Phase.MAIN):
    s = Game.new(4, 17, beginner=True).state
    s.phase = phase
    s.turn = 1
    s.dice_roll = 5 if phase == Phase.MAIN else 0
    return s


def place(s, p, v, level=1):
    s.owners[v] = p
    s.buildings[v] = level


def give(s, p, *counts):
    for r, n in enumerate(counts):
        s.resources[p][r] += n
        s.bank[r] -= n


def move(game, kind, a=-1, b=-1):
    game.step(encode(Action(kind, a, b)))


def choices(game, kind):
    return [a for a in map(decode, game.legal_actions()) if a.kind == kind]


@pytest.mark.parametrize("stock,blocked,expected", [
    (19, False, (2, 1)), (19, True, (0, 0)), (2, False, (0, 0)),
])
def test_production(stock, blocked, expected):
    s = position(Phase.PRE_ROLL)
    s.rng.choice = lambda _: 10
    place(s, 0, 0, 2)
    place(s, 1, 8)
    place(s, 2, 10)
    if blocked:
        s.robber = 0
    s.bank[4] = stock
    move(Game(s), K.ROLL)
    assert s.dice_roll == 10 and s.phase == Phase.MAIN
    assert (s.resources[0][4], s.resources[1][4]) == expected
    assert s.bank[4] == stock - sum(expected)
    assert s.resources[2][1] == 1


def test_single_claimant_shortage():
    s = position(Phase.PRE_ROLL)
    s.rng.choice = lambda _: 2
    place(s, 0, 1, 2)
    s.bank[2] = 1
    move(Game(s), K.ROLL)
    assert s.resources[0][2] == 1 and s.bank[2] == 0


def test_seven_and_steal():
    s = position(Phase.PRE_ROLL)
    s.rng.choice = lambda _: 7
    give(s, 0, 0, 7)
    give(s, 1, 9)
    give(s, 2, 0, 0, 8)
    place(s, 1, 0)
    place(s, 2, 8)
    place(s, 3, 7)
    game = Game(s)
    move(game, K.ROLL)
    assert s.pending_discards == [0, 4, 4, 0] and s.turn_player == 0
    for p, r in ((1, 0), (2, 2)):
        assert game.current_player == p and s.phase == Phase.DISCARD
        for _ in range(4):
            assert choices(game, K.DISCARD) == [Action(K.DISCARD, r)]
            move(game, K.DISCARD, r)
    assert game.current_player == 0 and s.phase == Phase.ROBBER
    moves = choices(game, K.MOVE_ROBBER)
    assert {a.b for a in moves if a.a == 0} == {1, 2}
    assert all(a.a != 9 for a in moves)
    assert Action(K.MOVE_ROBBER, 18) in moves
    move(game, K.MOVE_ROBBER, 0, 1)
    assert s.resources[0][0] == 1 and s.resources[1][0] == 4
    assert s.bank[0] == 14 and s.robber == 0 and s.phase == Phase.MAIN


def test_road_settlement_and_city():
    s = position()
    place(s, 0, 0)
    give(s, 0, 3, 3, 1, 3, 3)
    game = Game(s)
    assert {a.a for a in choices(game, K.BUILD_ROAD)} == {0, 1}
    move(game, K.BUILD_ROAD, 1)
    assert not choices(game, K.BUILD_SETTLEMENT)
    move(game, K.BUILD_ROAD, 7)
    assert choices(game, K.BUILD_SETTLEMENT) == [Action(K.BUILD_SETTLEMENT, 8)]
    move(game, K.BUILD_SETTLEMENT, 8)
    move(game, K.BUILD_CITY, 8)
    assert s.bank == [19] * 5 and s.buildings[8] == 2 and s.victory_points(0) == 3


@pytest.mark.parametrize("port,rate", [(-1, 4), (5, 3), (0, 2), (1, 4)])
def test_harbor_and_trade(port, rate):
    game = Game.new(2, 2, beginner=True)
    s = game.state
    move(game, K.BUILD_SETTLEMENT, s.board.vertex_harbor.index(port))
    assert s.trade_rates[0][0] == rate
    s.phase = Phase.MAIN
    give(s, 0, rate)
    s.bank[4] = 0
    game = Game(s)
    assert {a.b for a in choices(game, K.TRADE)} == {1, 2, 3}
    move(game, K.TRADE, 0, 3)
    assert s.resources[0] == [0, 0, 0, 1, 0]
    assert s.bank[0] == 19 and s.bank[3] == 18


def test_buy_wait_then_play_only_one():
    s = position()
    give(s, 0, 0, 0, 2, 2, 2)
    s.dev_deck = [D.KNIGHT, D.KNIGHT]
    game = Game(s)
    for _ in range(2):
        move(game, K.BUY_DEV)
        assert not choices(game, K.PLAY_KNIGHT)
    assert not choices(game, K.BUY_DEV)
    s.rng.choice = lambda _: 2
    for p in range(4):
        move(game, K.END_TURN)
        if p < 3:
            move(game, K.ROLL)
    move(game, K.PLAY_KNIGHT)
    move(game, K.MOVE_ROBBER, 3)
    assert s.phase == Phase.PRE_ROLL and s.knights[0] == 1
    move(game, K.ROLL)
    assert not choices(game, K.PLAY_KNIGHT) and s.dev_cards[0][0] == 1


@pytest.mark.parametrize("count,incumbent,expected", [
    (1, None, None), (2, None, 0), (2, 1, 1), (3, 1, 0),
])
def test_largest_army(count, incumbent, expected):
    s = position()
    s.knights[:2] = [count, 3 if incumbent else 0]
    s.largest_army = incumbent
    s.dev_cards[0][D.KNIGHT] = 1
    game = Game(s)
    move(game, K.PLAY_KNIGHT)
    assert s.largest_army == expected and s.knights[0] == count + 1
    move(game, K.MOVE_ROBBER, 3)
    assert s.phase == Phase.MAIN and sum(s.dev_cards[0]) == 0


def test_free_roads_and_last_piece():
    s = position(Phase.PRE_ROLL)
    place(s, 0, 0)
    s.dev_cards[0][D.ROAD_BUILDING] = 1
    game = Game(s)
    move(game, K.PLAY_ROAD_BUILDING)
    move(game, K.BUILD_ROAD, 1)
    assert s.phase == Phase.FREE_ROAD and s.free_roads == 1
    move(game, K.BUILD_ROAD, 7)
    assert s.phase == Phase.PRE_ROLL and s.bank == [19] * 5

    s = position()
    s.roads[:14] = [0] * 14
    s.dev_cards[0][D.ROAD_BUILDING] = 1
    game = Game(s)
    move(game, K.PLAY_ROAD_BUILDING)
    game.step(game.legal_actions()[0])
    assert s.roads.count(0) == 15 and s.phase == Phase.MAIN


@pytest.mark.parametrize("pair", [(2, 2), (0, 2)])
def test_plenty(pair):
    s = position()
    s.dev_cards[0][D.YEAR_OF_PLENTY] = 1
    s.bank[0] = 1
    s.bank[1] = 0
    game = Game(s)
    for a in choices(game, K.PLAY_YEAR_OF_PLENTY):
        assert 1 not in (a.a, a.b) and (a.a, a.b) != (0, 0)
    move(game, K.PLAY_YEAR_OF_PLENTY, *pair)
    assert s.resources[0] == [pair.count(i) for i in range(5)]
    assert s.bank[2] == 19 - pair.count(2)


def test_monopoly():
    s = position()
    s.dev_cards[0][D.MONOPOLY] = 1
    for p in range(4):
        give(s, p, p, 1)
    game = Game(s)
    assert len(choices(game, K.PLAY_MONOPOLY)) == 5
    move(game, K.PLAY_MONOPOLY, 0)
    assert [h[0] for h in s.resources] == [6, 0, 0, 0]
    assert [h[1] for h in s.resources] == [1] * 4


def test_hidden_vp_immediate_win_and_redaction():
    s = position()
    for v in (0, 1, 2, 7):
        place(s, 0, v, 2)
    place(s, 0, 10)
    give(s, 0, 0, 0, 1, 1, 1)
    s.dev_deck[-1] = D.VICTORY_POINT
    s.dev_played = True
    game = Game(s)
    move(game, K.BUY_DEV)
    assert game.winner == 0 and game.is_over and not game.legal_mask().any()
    assert s.public_view(0).my_vp == 10
    view = s.public_view(1)
    assert view.visible_vp[0] == 9 and view.dev_counts[0] == 1
    assert view.bought_this_turn == (0,) * 5
    assert not hasattr(view, "dev_deck") and not hasattr(view, "rng")
    with pytest.raises(ValueError):
        move(game, K.END_TURN)


def test_observation_ignores_private_changes():
    s = position()
    give(s, 1, 1)
    give(s, 2, 0, 1)
    s.dev_cards[1][4] = 1
    s.dev_cards[2][0] = 1
    snapshot = s.public_view(0)
    s.resources.reverse()
    s.dev_cards.reverse()
    s.dev_deck.reverse()
    s.rng.random()
    assert s.public_view(0) == snapshot
    assert s.public_view(1).resources == (0, 1, 0, 0, 0)


def test_draw():
    game = Game.new(2, 73, max_turns=1)
    while not game.is_over:
        game.step(game.legal_actions()[0])
    assert game.state.turn == 1 and game.winner is None and not game.legal_actions()


def test_plenty_when_only_one_card_remains():
    s = position()
    s.bank = [0, 1, 0, 0, 0]
    s.dev_cards[0][D.YEAR_OF_PLENTY] = 1
    game = Game(s)
    assert choices(game, K.PLAY_YEAR_OF_PLENTY) == [Action(K.PLAY_YEAR_OF_PLENTY, 1)]
    move(game, K.PLAY_YEAR_OF_PLENTY, 1)
    assert s.resources[0][1] == 1 and not any(s.bank)


def test_old_card_remains_playable_after_buying_same_kind():
    s = position()
    give(s, 0, 0, 0, 1, 1, 1)
    s.dev_cards[0][D.KNIGHT] = 1
    s.dev_deck = [D.KNIGHT]
    game = Game(s)
    move(game, K.BUY_DEV)
    move(game, K.PLAY_KNIGHT)
    assert s.dev_cards[0][0] == s.bought_this_turn[0] == 1
    assert not any(s.public_view(1).bought_this_turn)


def test_piece_limits_and_city_returns_settlement():
    s = position()
    for v in (0, 1, 2, 7, 10):
        place(s, 0, v)
    s.roads[7] = 0
    give(s, 0, 1, 1, 1, 3, 3)
    game = Game(s)
    assert not choices(game, K.BUILD_SETTLEMENT)
    move(game, K.BUILD_CITY, 0)
    assert Action(K.BUILD_SETTLEMENT, 8) in choices(game, K.BUILD_SETTLEMENT)
    for v in (1, 2, 7):
        place(s, 0, v, 2)
    give(s, 0, 0, 0, 0, 2, 3)
    assert not choices(Game(s), K.BUILD_CITY)
