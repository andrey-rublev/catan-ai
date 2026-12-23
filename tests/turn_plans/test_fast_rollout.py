"""The fast rollout policy and clones must be indistinguishable from the originals."""
from random import Random

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.engine.roads import BoardIndex
from catan.rl.fast_rollout import _sites, advance, choose


def states(seeds, noise=.3):
    """Random moves mixed in, so rare hands and cards turn up."""
    bot = HeuristicBot()
    for seed in seeds:
        game, rng = Game.new(4, seed=seed), Random(seed)
        while not game.is_over:
            moves = game.legal_actions()
            if game.state.phase > Phase.SETUP_ROAD:
                yield game, moves
            game.step(rng.choice(moves) if rng.random() < noise else bot.act(game, moves))


def test_every_choice_matches_the_heuristic_bot():
    bot, phases = HeuristicBot(), {}
    for game, moves in states(range(40)):
        s = game.state
        assert choose(s, game._board, bot, _sites(s.board)) == bot.act(game, moves)
        phases[s.phase] = phases.get(s.phase, 0) + (len(moves) > 1)
    assert all(phases[p] > 20 for p in (Phase.PRE_ROLL, Phase.DISCARD, Phase.ROBBER, Phase.MAIN, Phase.FREE_ROAD))


def index_of(board):
    # Neighbour order has no effect: road lengths take the longest of all trails.
    graphs = [{v: sorted(near) for v, near in graph.items()} for graph in board.graphs]
    return (graphs, board.frontiers, board.available, board.settlements, board.cities,
            board.tile_players, [sorted(x) for x in board.production])


def test_clones_are_equal_and_independent():
    for n, (game, _) in enumerate(states(range(4))):
        if n % 25:
            continue
        before = game.state.public_view(0), repr(index_of(game._board)), game.state.rng.getstate()
        twin = game.clone()
        assert index_of(twin._board) == index_of(BoardIndex(game.state))
        assert twin.state.rng.getstate() == before[2]
        twin.random_playout(Random(n))
        assert (game.state.public_view(0), repr(index_of(game._board)), game.state.rng.getstate()) == before


def test_rollouts_match_the_original_loop():
    from catan.rl.model import PolicyValue
    from catan.rl.search import SearchBot, SearchConfig

    class Original(HeuristicBot):
        """A subclass takes the original path."""

    fast = SearchBot(PolicyValue(8).cpu_weights(), SearchConfig())
    slow = SearchBot(fast.weights, SearchConfig())
    slow.fast = Original()
    for n, (game, _) in enumerate(states(range(4))):
        if n % 25:
            continue
        p, ends = game.current_player, []
        for bot in (fast, slow):
            sim, dice = game.clone(), Random(n)
            bot._advance(sim, p, game.state.turn + 4, dice)
            ends.append((sim.state.public_view(p), sim.state.rng.getstate(), dice.getstate()))
        assert ends[0] == ends[1]


def test_value_only_pass_matches_predict():
    from catan.engine import ACTION_SPACE_SIZE
    from catan.rl.encode import encode
    from catan.rl.model import PolicyValue
    from catan.rl.rollout import predict, predict_values

    x = np.stack([encode(g.state.public_view(0)).flat() for g, _ in states([1])][:40])
    for blocks in (0, 2):
        weights = PolicyValue(32, blocks).cpu_weights()
        _, values = predict(weights, x, np.ones((len(x), ACTION_SPACE_SIZE), bool))
        assert np.array_equal(predict_values(weights, x), values)
        np.testing.assert_allclose(predict_values(weights, x, skip_zeros=True), values, rtol=1e-5)
