from random import Random

import pytest

from catan.engine import Game


@pytest.mark.parametrize("players", (2, 3, 4))
def test_rollout_replays_step_by_step(players):
    for seed in range(10):
        a, b = Random(seed), Random(seed)
        game = Game.new(players, seed, separate_red=seed % 2 == 0)
        for _ in range(31):
            game.step(game.legal_actions()[0])
        clone = game.clone()
        count = clone.random_playout(a)
        for _ in range(count):
            moves = game.legal_actions()
            game.step(moves[0] if len(moves) == 1 else b.choice(moves))
        assert clone.is_over and game.is_over
        assert clone.random_playout(a) == 0
        for seat in range(players):
            assert game.state.public_view(seat) == clone.state.public_view(seat)
        assert a.getstate() == b.getstate()
        assert clone.state.rng.getstate() == game.state.rng.getstate()
