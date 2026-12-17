"""Uniform self-play. Include seed and action number in invariant failures."""
from random import Random

from catan.engine import ActionType as K, Game, Phase, decode
from catan.engine.board import EDGE_VERTICES, VERTEX_EDGES, VERTEX_NEIGHBORS
from catan.engine.state import DECK


def reference_length(s, p):
    # Exhaustive reference, starting at *every* endpoint, including loops.
    def extend(v, used):
        if used and s.owners[v] not in (-1, p):
            return len(used)
        best = len(used)
        for e in VERTEX_EDGES[v]:
            if s.roads[e] == p and e not in used:
                best = max(best, extend(sum(EDGE_VERTICES[e]) - v, used | {e}))
        return best

    return max(extend(v, set()) for v in range(54))


def check_board(game, context):
    s = game.state
    for v, owner in enumerate(s.owners):
        assert (owner == -1) == (s.buildings[v] == 0), context
        if owner != -1:
            assert all(s.owners[u] == -1 for u in VERTEX_NEIGHBORS[v]), context
    for p in range(s.num_players):
        pieces = [s.buildings[v] for v, q in enumerate(s.owners) if q == p]
        assert pieces.count(1) <= 5 and pieces.count(2) <= 4 and s.roads.count(p) <= 15, context
        assert reference_length(s, p) == s.road_lengths[p], context
        roads = {e for e, uv in enumerate(EDGE_VERTICES) if s.roads[e] == -1 and
                 any(s.owners[v] == p or (s.owners[v] == -1 and
                     any(s.roads[j] == p for j in VERTEX_EDGES[v])) for v in uv)}
        assert game._board.frontiers[p] == roads, context
        assert min(s.dev_cards[p]) >= 0, context
    for scores, award, minimum in ((s.knights, s.largest_army, 3),
                                   (s.road_lengths, s.longest_road, 5)):
        if award is not None:
            assert scores[award] == max(scores) >= minimum, context
        else:
            assert max(scores) < minimum or scores.count(max(scores)) > 1, context
    for card in range(5):
        left = s.dev_deck.count(card) + sum(hand[card] for hand in s.dev_cards)
        assert left <= DECK.count(card), context
        if card == 0:
            assert left + sum(s.knights) == DECK.count(card), context
        if card == 4:
            assert left == 5, context
    assert game.legal_actions() == Game(s.clone()).legal_actions(), context


def test_2000_random_games():
    scoring = {K.BUILD_SETTLEMENT, K.BUILD_CITY, K.BUILD_ROAD, K.BUY_DEV, K.PLAY_KNIGHT}
    for seed in range(2000):
        rng = Random(seed + 5000)
        game = Game.new(2 + seed % 3, seed)
        s = game.state
        points = [0] * s.num_players
        step = 0
        while not game.is_over:
            step += 1
            context = seed, step
            moves = game.legal_actions()
            assert moves and step < 100_000 and 0 <= game.current_player < s.num_players, context
            i = rng.choice(moves)
            game.step(i)
            for cards in zip(s.bank, *s.resources):
                assert sum(cards) == 19 and min(cards) >= 0, context
            if decode(i).kind in scoring:
                points = [0] * s.num_players
                for v, p in enumerate(s.owners):
                    if p != -1:
                        points[p] += s.buildings[v]
                for p in range(s.num_players):
                    points[p] += 2 * (p == s.longest_road) + 2 * (p == s.largest_army)
                    assert s.visible_vp(p) == points[p], context
                    points[p] += s.dev_cards[p][4]
                    assert s.victory_points(p) == points[p], context
            if step % 250 == 0:
                check_board(game, context)
            assert (points[s.turn_player] >= 10) == (game.winner is not None), context
        check_board(game, context)
        assert not game.legal_actions() and s.phase == Phase.OVER, context
        assert 1 <= s.turn <= s.max_turns, context
        assert game.winner == s.turn_player or (game.winner is None and s.turn == 500), context
