"""Exercise the production game loop with lightweight deterministic players."""
from pathlib import Path

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl.next63 import features
from tools import next63


def test_self_play_and_four_seat_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    games = []
    focal = []
    setup = []
    new = Game.new

    def create(*args, **kwargs):
        game = new(*args, **kwargs)
        assert game.state.player_trades
        games.append(game)
        return game

    class Player(HeuristicBot):
        def act(self, game, legal_actions):
            if self is candidate:
                assert game.state.turn == 0
                if game.state.phase == Phase.SETUP_SETTLEMENT:
                    focal.append(game.current_player)
            if not game.state.turn and len(games) == 1:
                setup.append(game.state.setup_index)
            return super().act(game, legal_actions)

    hard, candidate = Player(), Player()
    monkeypatch.setattr(next63, "bot", lambda path, weights=(): candidate if weights else hard)
    monkeypatch.setattr(Game, "new", staticmethod(create))
    seed = 2_704_000_000_700
    seats = (0, 1, 2, 3)
    train = next63.play(seed, path=Path(), weights=(), seats=seats)
    assert len(games) == 1 and train["winner"] == games[0].winner
    assert not focal and setup
    reference = new(4, seed=seed, player_trades=True)
    while not reference.state.turn:
        reference.step(hard.act(reference, reference.legal_actions()))
    np.testing.assert_array_equal(train["x"], features(reference.state.public_view(0)))

    result = next63.play(seed+1, path=Path(), weights=(1.,), seats=seats)
    assert len(games) == 5 and all(game.is_over for game in games)
    assert all(game.state.board == games[1].state.board for game in games[1:])
    assert result["winners"] == [game.winner for game in games[1:]]
    assert result["seats"] == list(seats)
    assert focal == [0, 0, 1, 1, 2, 2, 3, 3]
