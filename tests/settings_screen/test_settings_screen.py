"""The settings screen: what is fitted, and that each setting reaches the bot."""
import numpy as np
import pytest

from catan.engine import Game
from catan.rl import native
from catan.rl.trading import room_moves
from tools import settings_screen as S

pytestmark = pytest.mark.skipif(native._LIB is None or not all(p.exists() for p in (S.HARD, *S.NETS.values())),
                                reason="needs the compiled library and the networks")
NAMES = list(S.KNOBS)


def test_todays_levels_are_todays_hard():
    from tools.next69 import hard
    today, plain = [S.build(S.TODAY) for _ in range(4)], [hard() for _ in range(4)]
    assert today[0].planner.config == plain[0].planner.config and today[0].negotiator.policy == plain[0].negotiator.policy
    game = Game.new(4, seed=S.SCREEN - 5, player_trades=True)
    while not game.is_over:
        moves, p = room_moves(game), game.current_player
        move = moves[0] if len(moves) == 1 else today[p].act(game, moves)
        assert len(moves) == 1 or move == plain[p].act(game, moves)
        game.step(move)


def test_every_setting_reaches_the_bot():
    for k, (name, values) in enumerate(S.KNOBS.items()):
        for i, value in enumerate(values):
            bot = S.build(tuple(i if j == k else t for j, t in enumerate(S.TODAY)))
            part, _, key = name.partition(".")
            where = dict(policy=bot.negotiator.policy, offers=bot.negotiator, search=bot.planner.config).get(part)
            if where is not None:
                assert getattr(where, key) == value
            elif name == "width":
                assert bot.negotiator.limit == (60 if value == "offers3" else 24)
            else:
                assert bot.planner.weights is S.network(value)
            assert bot.negotiator.replies.policy.margin == .012  # The model of the rivals stays as it is.


def test_the_fit_finds_planted_effects():
    rng, n = np.random.default_rng(1), 60_000
    levels = np.stack([S.draw(i) for i in range(n)])
    effects = {("policy.risk", 2): .15, ("values", 1): .1, ("search.rounds", 1): -.2}
    score = np.array([0., .05, .1, 0.]) + sum(e * (levels[:, :, NAMES.index(k)] == i) for (k, i), e in effects.items())
    winner = (score + rng.gumbel(size=score.shape)).argmax(1)
    w, cov = S.logit(np.concatenate((S.columns(levels), np.broadcast_to(np.eye(4)[:, 1:], (n, 4, 3))), -1), winner)
    error, at = np.sqrt(np.diag(cov)), 0
    for k, (name, values) in enumerate(S.KNOBS.items()):
        for i in range(len(values)):
            if i != S.TODAY[k]:
                assert abs(w[at] - effects.get((name, i), 0.)) < 4.5 * error[at], (name, i)
                at += 1
    assert at + 3 == len(w) and error[:at].max() < .015
