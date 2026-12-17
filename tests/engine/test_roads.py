import pytest

from catan.engine import Action, ActionType as K, Game, Phase, encode, longest_road_length


def position(*chains):
    s = Game.new(4, 123).state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 1, 4
    for p, roads in enumerate(chains):
        for e in roads:
            s.roads[e] = p
        s.road_lengths[p] = longest_road_length(s, p)
    s.resources[0] = [3, 3, 1, 1, 0]
    return s


def test_cycles_branches_and_cut_endpoints():
    # Hex 0 and a spur on either side.
    s = position([0, 1, 7, 12, 11, 6, 2, 10])
    assert s.road_lengths[0] == 7
    s.owners[4] = 1
    assert longest_road_length(s, 0) == 6
    s.owners[7] = 2
    assert longest_road_length(s, 0) == 3
    assert longest_road_length(position([1, 2, 7]), 0) == 2


def test_cannot_extend_through_opponent():
    s = position([1])
    s.owners[4], s.buildings[4] = 1, 1
    game = Game(s)
    assert encode(Action(K.BUILD_ROAD, 7)) not in game.legal_actions()
    assert encode(Action(K.BUILD_ROAD, 0)) in game.legal_actions()


def test_road_threshold_tie_and_overtake():
    s = position(range(4), range(66, 71))
    s.longest_road = 1
    game = Game(s)
    game.step(encode(Action(K.BUILD_ROAD, 4)))
    assert s.road_lengths[:2] == [5, 5] and s.longest_road == 1
    game.step(encode(Action(K.BUILD_ROAD, 5)))
    assert s.road_lengths[:2] == [6, 5] and s.longest_road == 0


@pytest.mark.parametrize("third,expected", [([], 2), ([33, 39, 49, 54, 62], None)])
def test_break_with_unique_or_tied_challengers(third, expected):
    s = position([7], range(6), range(66, 71), third)
    s.longest_road = 1
    game = Game(s)
    game.step(encode(Action(K.BUILD_SETTLEMENT, 4)))
    assert s.road_lengths[1] == 4 and s.longest_road == expected


def test_transferred_award_waits_for_owner_turn():
    s = position([7], range(6), range(66, 71))
    for v in (20, 22, 24, 26):
        s.owners[v], s.buildings[v] = 2, 2
    s.longest_road = 1
    game = Game(s)
    game.step(encode(Action(K.BUILD_SETTLEMENT, 4)))
    assert not game.is_over and s.victory_points(2) == 10
    game.step(encode(Action(K.END_TURN)))
    s.rng.choice = lambda _: 2
    game.step(encode(Action(K.ROLL)))
    game.step(encode(Action(K.END_TURN)))
    assert game.winner == 2 and s.turn_player == 2
