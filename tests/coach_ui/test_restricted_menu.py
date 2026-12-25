"""Replays ask the coach about public moves only, so Hard's own pick may be missing from the menu."""
from types import SimpleNamespace

import numpy as np
import pytest

from catan.engine import ACTION_SPACE_SIZE, Game
from catan.server import coach


def test_pick_outside_the_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    view, legal = (game := Game.new(4, seed=11)).state.public_view(0), game.legal_actions()
    logits = np.zeros(ACTION_SPACE_SIZE)
    logits[legal[3]] = 1
    monkeypatch.setattr(coach, "network", lambda *_: (logits, None))
    policy = lambda pick: SimpleNamespace(bot=SimpleNamespace(act=lambda *_: pick))

    menu = legal[1:]
    assert coach.shortlist(policy(legal[2]), view, menu)[:2] == [legal[2], legal[3]]
    moves = coach.shortlist(policy(legal[0]), view, menu)  # Never name a move the menu left out.
    assert moves[0] == legal[3] and set(moves) <= set(menu)
    with pytest.raises(ValueError, match="unavailable"):
        coach.shortlist(policy(ACTION_SPACE_SIZE - 1), view, menu)
