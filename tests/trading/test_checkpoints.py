from dataclasses import asdict
from pathlib import Path

import numpy as np

import pytest

from catan.engine import Action, ActionType, Game, Phase, actions as A, encode
from catan.rl.encode import decision

torch = pytest.importorskip("torch")
from catan.rl.agent import NeuralBot
from catan.rl.model import PolicyValue
from catan.rl.search import SearchConfig


@pytest.mark.parametrize("run", ["full-v1", "v2a", "v3a", "v3a-plus"])
def test_checkpoint_compatibility(run: str, tmp_path: Path) -> None:
    path = Path("checkpoints") / run / "best.pt"
    if not path.exists():
        path = tmp_path / "best.pt"
        model = PolicyValue(32, int(run != "full-v1"))
        data = dict(hidden=32, arch=model.arch, model=model.state_dict())
        if run.startswith("v3"):
            data["search"] = asdict(SearchConfig(draft=run.endswith("plus")))
        torch.save(data, path)
    bot = NeuralBot(path)
    g = Game.new(seed=5, player_trades=True)
    while g.state.phase != Phase.MAIN:
        g.step(g.legal_actions()[0])
    x, mask = decision(g)
    assert x.shape == (1684,) and mask.shape == (330,)
    assert any(i >= A.OFFER for i in g.legal_actions())
    legacy = g.clone()
    legacy.state.player_trades = False
    assert len(legacy.legal_actions()) > 1
    old_x, old_mask = decision(legacy)
    assert np.array_equal(x, old_x) and np.array_equal(mask, old_mask)
    assert bot.act(g, g.legal_actions()) == bot.act(legacy, legacy.legal_actions()) < 330
    # Set up an attractive, affordable offer with no obvious leader.
    s = g.state
    s.resources = [[2, 0, 0, 0, 0], [0, 2, 0, 0, 0], [0] * 5, [0] * 5]
    s.bank = [17, 17, 19, 19, 19]
    g = Game(s)
    g.step(encode(Action(ActionType.OFFER, 0, 1)))
    assert A.ACCEPT in g.legal_actions()
    assert bot.act(g, g.legal_actions()) == A.DECLINE
    enabled = NeuralBot(path, trades=True)
    assert enabled.act(g, g.legal_actions()) == A.ACCEPT
