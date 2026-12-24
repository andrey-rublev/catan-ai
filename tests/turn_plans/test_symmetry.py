"""An averaged network must answer alike for every turn of the board, and leave ordinary networks alone."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import symmetry
from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game, Phase, actions as A
from catan.engine.board import EDGE_VERTICES, TILE_VERTICES
from catan.rl import adaptive, rollout, search, trade_search_value, turn_plans
from catan.rl.encode import INPUT_SIZE, TILES, VERTICES, encode
from value_gaps import symmetries


def weights() -> rollout.Weights:
    rng, hidden = np.random.default_rng(0), 16
    shapes = {"first": (hidden, INPUT_SIZE), "blocks.0.1": (hidden, hidden), "blocks.0.3": (hidden, hidden),
              "value": (1, hidden), "policy": (ACTION_SPACE_SIZE, hidden), "context": (2 * VERTICES[1], hidden)}
    w = {f"{k}.weight": rng.normal(0, .3, s) for k, s in shapes.items()}
    w |= {f"{k}.bias": rng.normal(0, .3, s[0]) for k, s in shapes.items()}
    w |= {f"{k}.{part}": rng.normal(1, .1, hidden) for k in ("norm", "blocks.0.0") for part in ("weight", "bias")}
    return w | {"site.weight": rng.normal(size=(2, VERTICES[1])), "production.weight": rng.normal(size=(hidden, 20))}


def positions() -> np.ndarray:
    game, bot, out = Game.new(4, seed=3), HeuristicBot(), []
    while len(out) < 5:
        if game.state.turn > 25 and game.state.phase == Phase.MAIN:
            out.append(encode(game.state.public_view(game.current_player)).flat())
        game.step(bot.act(game, game.legal_actions()))
    return np.stack(out)


def test_moves_turn_with_the_board():
    start = TILES[0] * TILES[1]
    for columns in symmetries():
        actions = symmetry.turned_actions(columns)
        assert sorted(actions) == list(range(ACTION_SPACE_SIZE))
        corner = actions[A.SETTLEMENT:A.SETTLEMENT + 54] - A.SETTLEMENT
        # The input of a corner arrives where its settlement and city moves arrive.
        for i, image in enumerate(corner):
            assert columns[start + image * VERTICES[1]] == start + i * VERTICES[1]
        np.testing.assert_array_equal(actions[A.CITY:A.CITY + 54] - A.CITY, corner)
        for i, ends in enumerate(EDGE_VERTICES):
            assert set(EDGE_VERTICES[actions[A.ROAD + i] - A.ROAD]) == set(corner[list(ends)])
        for i, corners in enumerate(TILE_VERTICES):
            tile, victim = divmod(actions[A.ROBBER + 5 * i:A.ROBBER + 5 * i + 5] - A.ROBBER, 5)
            assert set(TILE_VERTICES[tile[0]]) == set(corner[list(corners)]) and (tile == tile[0]).all()
            np.testing.assert_array_equal(victim, range(5))


def test_a_turned_copy_answers_for_the_turned_board():
    w, x, mask = weights(), positions(), np.ones((5, ACTION_SPACE_SIZE), bool)
    for columns in symmetries():
        logits, values = rollout.predict(symmetry.turned(w, columns), x, mask)
        other, expected = rollout.predict(w, x[:, columns], mask)
        np.testing.assert_allclose(values, expected)
        np.testing.assert_allclose(logits, other[:, symmetry.turned_actions(columns)])


def test_the_average_does_not_depend_on_the_turn():
    average, x, mask = symmetry.Averaged(weights()), positions(), np.ones((5, ACTION_SPACE_SIZE), bool)
    mask[:, :3] = False
    logits, values = symmetry.predict(average, x, mask)
    assert np.isneginf(logits[:, :3]).all() and np.isfinite(logits[:, 3:]).all()
    np.testing.assert_allclose(symmetry.predict_values(average, x, skip_zeros=True), values)
    assert np.ptp([rollout.predict(copy, x, mask)[1] for copy in average.copies], 0).max() > .001
    for columns in symmetries():
        again, same = symmetry.predict(average, x[:, columns], np.ones_like(mask))
        np.testing.assert_allclose(same, values)
        np.testing.assert_allclose(again[:, symmetry.turned_actions(columns)][:, 3:], logits[:, 3:])


def test_ordinary_weights_are_untouched(monkeypatch):
    for module, name in ((search, "predict"), (trade_search_value, "predict"),
                         (adaptive, "predict_values"), (turn_plans, "predict_values")):
        monkeypatch.setattr(module, name, getattr(module, name))  # Undo the installation afterwards.
    symmetry.install()
    w, x, mask = weights(), positions(), np.ones((5, ACTION_SPACE_SIZE), bool)
    for a, b in zip(search.predict(w, x, mask), rollout.predict(w, x, mask)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(turn_plans.predict_values(w, x), rollout.predict_values(w, x))
