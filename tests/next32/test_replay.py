from collections import Counter

import pytest

from catan.engine import Game, Phase, actions as A
from catan.rl.loss_analysis import PAIRS, continuation, probes, replay, summarize


def test_paired_continuation_leaves_original_untouched() -> None:
    game = Game.new(seed=101)
    while not game.state.turn:
        game.step(game.legal_actions()[0])
    before = game.state.public_view(0), game.state.rng.getstate()
    assert continuation(game, A.ROLL, 17) == continuation(game, A.ROLL, 17)
    assert (game.state.public_view(0), game.state.rng.getstate()) == before


def test_blocked_knight_requires_legal_play() -> None:
    game = Game.new(seed=34)
    while not game.state.turn:
        game.step(game.legal_actions()[0])
    s = game.state
    s.robber = s.board.vertex_tiles[s.owners.index(0)][0]
    assert "blocked" not in probes(game, A.ROLL, Counter())
    s.dev_cards[0][0] = 1
    s.dev_deck.remove(0)
    assert probes(Game(s), A.ROLL, Counter()) == {"blocked": A.KNIGHT}
    s.phase = Phase.MAIN
    assert probes(Game(s), A.END_TURN, Counter())["knight"] == A.KNIGHT


def test_replay_rejects_incomplete_trace() -> None:
    with pytest.raises(ValueError, match="trace"):
        replay(dict(seed=4, seat=None, actions=[], winner=None))


def test_estimate_counts_one_opportunity_per_seat_and_clusters_by_board() -> None:
    rows = [dict(field="champion", seed=i, won=won, counts={"probe_road": 3},
                 tests={"road": [24, 5, 6, delta]} if delta else {})
            for i, won, delta in [(1, True, -PAIRS), (1, False, PAIRS),
                                  (2, False, PAIRS), (3, True, 0)]]
    result = summarize(rows)["champion"]
    assert result["losses"]["events"]["probe_road"] == 6
    assert result["probes"]["road"] == dict(wins=1, losses=2, delta=1, se=1)
