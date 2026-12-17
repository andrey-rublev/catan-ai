from random import Random

import pytest

from catan.bots import HeuristicBot, HeuristicWeights, RandomBot
from catan.engine import Action, ActionType as K, DevCard, Game, Phase, decode, encode


def position(hand: tuple[int, ...]) -> Game:
    """One settlement and two roads reaching a second buildable location."""
    s = Game.new(seed=12, beginner=True).state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 1, 6
    s.owners[0], s.buildings[0] = 0, 1
    first = s.board.vertex_edges[0][0]
    second = next(e for e in s.board.vertex_edges[s.board.vertex_neighbors[0][0]]
                  if e != first)
    s.roads[first] = s.roads[second] = 0
    s.resources[0] = list(hand)
    s.bank = [19 - n for n in hand]
    return Game(s)


def decide(game: Game) -> Action:
    moves = game.legal_actions()
    i = HeuristicBot().act(game, moves)
    assert i in moves
    return decode(i)


def test_random_uses_seeded_uniform_choice() -> None:
    game = Game.new(seed=0)
    bot, rng = RandomBot(37), Random(37)
    moves = game.legal_actions()
    assert [bot.act(game, moves) for _ in range(100)] == [rng.choice(moves) for _ in range(100)]


@pytest.mark.parametrize(("hand", "kind"), [
    ((1, 1, 1, 2, 3), K.BUILD_CITY),
    ((1, 1, 1, 1, 1), K.BUILD_SETTLEMENT),
    ((0, 0, 1, 1, 1), K.BUY_DEV),
])
def test_build_priority(hand: tuple[int, ...], kind: K) -> None:
    assert decide(position(hand)).kind == kind


def test_trade_preserves_city_and_uses_best_port() -> None:
    game = position((2, 4, 0, 2, 2))
    game.state.trade_rates[0][0] = 2
    assert decide(game) == Action(K.TRADE, 0, 4)
    game.step(encode(Action(K.TRADE, 0, 4)))
    assert decide(game).kind == K.BUILD_CITY


def test_discard_keeps_city() -> None:
    game = position((0, 0, 5, 2, 3))
    game.state.phase = Phase.DISCARD
    game.state.pending_discards[0] = 5
    for _ in range(5):
        assert decide(game) == Action(K.DISCARD, 2)
        game.step(encode(Action(K.DISCARD, 2)))
    assert game.state.resources[0] == [0, 0, 0, 2, 3]


def test_knight_for_army_or_blocked_income() -> None:
    game = position((0,) * 5)
    s = game.state
    s.phase, s.dice_roll = Phase.PRE_ROLL, 0
    s.dev_cards[0][DevCard.KNIGHT] = 1
    assert decide(Game(s)).kind == K.PLAY_KNIGHT
    s.knights[0], s.largest_army = 3, 0
    assert decide(Game(s)).kind == K.ROLL
    s.robber = s.board.vertex_tiles[0][0]
    assert decide(Game(s)).kind == K.PLAY_KNIGHT


def test_robber_avoids_self_and_steals_from_leader() -> None:
    game = position((0,) * 5)
    s = game.state
    s.phase = Phase.ROBBER
    # Offer two victims on the same tile and also a tile shared with us.
    for v, p, level in [(s.board.tile_vertices[17][0], 1, 1),
                        (s.board.tile_vertices[17][3], 2, 2),
                        (s.board.tile_vertices[0][3], 2, 2)]:
        s.owners[v], s.buildings[v] = p, level
    s.resources[1][0] = s.resources[2][0] = 1
    s.bank[0] -= 2
    assert decide(Game(s)) == Action(K.MOVE_ROBBER, 17, 2)


def test_site_weights_and_snapshot_decisions() -> None:
    game = Game.new(seed=0, beginner=True)
    view = game.state.public_view(0)
    moves = game.legal_actions()
    bot = HeuristicBot(HeuristicWeights(generic_port=100))
    chosen = bot.choose(view, moves)
    assert view.board.vertex_harbor[decode(chosen).a] == 5
    assert bot.act(game, moves) == chosen


def test_hidden_information_does_not_change_decisions() -> None:
    game = position((1, 1, 1, 1, 1))
    s = game.state
    s.resources[1][0] = s.resources[2][1] = 1
    s.bank[0] -= 1
    s.bank[1] -= 1
    s.dev_cards[1][DevCard.VICTORY_POINT] = s.dev_cards[2][DevCard.KNIGHT] = 1
    before, action = s.public_view(0), decide(game)
    s.resources[1], s.resources[2] = s.resources[2], s.resources[1]
    s.dev_cards[1], s.dev_cards[2] = s.dev_cards[2], s.dev_cards[1]
    s.dev_deck.reverse()
    assert before == s.public_view(0)
    assert decide(game) == action
