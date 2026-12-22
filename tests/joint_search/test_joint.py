from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from catan.engine import Game
from catan.rl.joint_league import rotations, summarize
from catan.rl.joint_search import BASE, CONTROLS, DEFAULT, latin
from catan.rl.model import PolicyValue, load_model
from catan.rl.search import SearchBot, SearchConfig


def test_stratification_and_weights_only_loading(tmp_path: Path) -> None:
    design = latin()
    assert len(design) == 12 and design == latin()
    for key, bins in (("prior", 12), ("temperature", 12), ("close_gap", 12),
                      ("draft_weight", 12), ("top_k", 3), ("samples", 4),
                      ("tile", 2), ("balanced_opening", 2), ("defense_vp", 3)):
        counts = Counter(getattr(cfg, key) for cfg in design.values())
        assert len(counts) == bins and set(counts.values()) == {12 // bins}
    assert "joint" not in asdict(BASE)
    assert SearchConfig(**asdict(BASE)) == BASE
    path = tmp_path / "candidate.pt"
    model = PolicyValue(8)
    for cfg in (BASE, *design.values(), *CONTROLS.values()):
        torch.save(dict(hidden=8, model=model.state_dict(), search=asdict(cfg)), path)
        assert load_model(path).search == cfg


@pytest.mark.parametrize("bad", [dict(adaptive=False), dict(worlds=1), dict(temperature=0),
                                 dict(close_gap=-.1), dict(defense_vp=11), dict(reply_paths=13)])
def test_invalid_tuning(bad: dict) -> None:
    with pytest.raises(ValueError):
        replace(DEFAULT, **bad)


def test_unchanged_default_and_combination(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = PolicyValue(8).cpu_weights()
    game = Game.new(seed=324)
    moves = game.legal_actions()
    before = game.state.rng.getstate()
    assert SearchBot(weights, DEFAULT).act(game, moves) == SearchBot(weights, BASE).act(game, moves)
    triple = SearchBot(weights, CONTROLS["fast_triple"])
    assert triple.rollout_steps == 12 and triple.joint.tile
    from catan.rl import forecast

    calls = []
    original = forecast._evaluate

    def record(bot, view, moves, rng, scores, shortlist, **options):
        calls.append((options.get("reply", False), options.get("realistic", False),
                      len(shortlist), bot.config.reply_paths))
        return original(bot, view, moves, rng, scores, shortlist, **options)

    monkeypatch.setattr(forecast, "_evaluate", record)
    assert triple.act(game, moves) in moves
    assert calls[:2] == [(False, False, 10, 1), (False, True, 2, 1)]
    assert calls[2:] == [(True, False, 2, 1)] * 14
    assert before == game.state.rng.getstate()


def test_branch_sharing_matches_independent_games() -> None:
    class Policy:
        def __init__(self, index: int):
            self.index = index

        def act(self, game: Game, moves: list[int]) -> int:
            return moves[self.index % len(moves)]

    seed = 8921000003
    champion = Policy(0)
    bots = {"first": champion, "last": Policy(-1), "other": Policy(5)}
    board = rotations(seed, champion, bots)
    for key, bot in bots.items():
        for seat in range(4):
            game = Game.new(seed=seed)
            while not game.is_over:
                actor = bot if game.current_player == seat else champion
                game.step(actor.act(game, game.legal_actions()))
            assert board["winners"][key][seat] == game.winner
    assert board["winners"]["first"] == [board["baseline"]] * 4
    row = summarize([board], list(bots), seed)["results"]["first"]
    assert row["gained"] == row["lost"] == 0
    with pytest.raises(ValueError):
        summarize([board], list(bots), seed + 1)
