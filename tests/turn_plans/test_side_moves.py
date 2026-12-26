"""Robber targets and discards may be compared by rollouts. Everything else, and every older model, stays as it was."""
from dataclasses import asdict
from pathlib import Path
from random import Random
import re
import sys

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl.search import JointSearch, OpeningSearch, SearchBot, SideSearch, TurnSearch, determinize, load_config

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
HARD = ROOT / "checkpoints" / "v11a-turns"
SMALL = dict(top_k=1, samples=1, draft=True, adaptive=True, balanced_opening=True, endgame=True)
BUDGET = dict(plan_limit=10, plan_keep=3, plan_worlds=2, plan_final=3, plan_errors=0., plan_lead=0.)
SIDES = (Phase.ROBBER, Phase.DISCARD)


@pytest.fixture(scope="module")
def weights():
    torch = pytest.importorskip("torch")
    from catan.rl.model import PolicyValue

    torch.manual_seed(3)
    return PolicyValue(32).cpu_weights()


def side_positions(seeds):
    bot = HeuristicBot()
    for seed in seeds:
        game = Game.new(4, seed=seed)
        while not game.is_over:
            moves = game.legal_actions()
            if game.state.phase in SIDES and len(moves) > 1:
                yield game, moves
            game.step(bot.act(game, moves))


def test_settings_round_trip_and_older_models_keep_their_class():
    config = SideSearch(**SMALL, **BUDGET)
    again = load_config(asdict(config))
    assert again == config and type(again) is SideSearch
    for older in (TurnSearch(**SMALL), OpeningSearch(**SMALL | dict(balanced_opening="rival_blend"))):
        assert "sides" not in asdict(older) and type(load_config(asdict(older))) is type(older)
    with pytest.raises(ValueError):
        SideSearch(**SMALL, sides=False)


def test_choices_are_legal_repeatable_and_blind_to_hidden_cards(weights):
    bot = SearchBot(weights, SideSearch(**SMALL, **BUDGET))
    plain = SearchBot(weights, TurnSearch(**SMALL, **BUDGET))
    strict = SearchBot(weights, SideSearch(**SMALL, **BUDGET | dict(plan_lead=1.)))
    changed = dict.fromkeys(SIDES, 0)
    for game, moves in side_positions(range(2)):
        before = game.state.public_view(game.current_player)
        move, usual = bot.act(game, moves), plain.act(game, moves)
        assert move in moves and move == bot.act(game.clone(), moves)
        assert game.state.public_view(game.current_player) == before
        assert strict.act(game, moves) == usual  # nothing can lead by a whole win
        other = determinize(before, Random(77))
        assert bot.act(other, other.legal_actions()) == move
        changed[game.state.phase] += move != usual
    assert all(changed.values())


def test_other_phases_are_unchanged(weights):
    bots = [SearchBot(weights, kind(**SMALL, **BUDGET)) for kind in (SideSearch, TurnSearch)]
    game, checked = Game.new(4, seed=4), 0
    while not game.is_over and game.state.turn < 30:
        moves = game.legal_actions()
        move = HeuristicBot().act(game, moves)
        if len(moves) > 1 and game.state.turn and game.state.phase not in SIDES:
            assert bots[0].act(game, moves) == bots[1].act(game, moves)
            checked += 1
        game.step(move)
    assert checked > 10


def test_the_gate_releases_the_bot_of_the_match(tmp_path):
    pytest.importorskip("torch")
    if not (HARD / "best.pt").exists() or not (HARD / "hard.npz").exists():
        pytest.skip("needs v11a-turns")
    import side_moves as tool
    from catan.rl import release_gate as release
    from catan.rl.agent import NeuralBot
    from catan.rl.trading import room_moves

    player = release._prepare(HARD / "best.pt", tmp_path / "best.pt", sides=True)
    assert type(player.search) is SideSearch
    served = [NeuralBot(tmp_path / "best.pt", trades=True), release._CachedTrader(player)]
    hard, seen, changed = tool.trader("fast"), set(), 0
    game = Game.new(4, seed=2_579_000_000_000, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        move = moves[0] if len(moves) == 1 else hard.act(game, moves)
        if game.state.phase in SIDES and len(moves) > 1:
            view, usual = game.state.public_view(game.current_player), move
            rng = Random(f"side:{view.turn}:{game.current_player}:{sum(view.resources)}")
            move = tool.pick("fast", view, moves, usual, rng)
            assert [bot.act(game, moves) for bot in served] == [move] * 2
            seen.add(game.state.phase)
            changed += move != usual
        game.step(move)
    assert seen == set(SIDES) and changed


def test_the_gate_needs_turn_plans(tmp_path):
    pytest.importorskip("torch")
    old = ROOT / "checkpoints" / "v7a-trader" / "best.pt"
    if not old.exists():
        pytest.skip("needs v7a-trader")
    from catan.rl import release_gate as release

    with pytest.raises(ValueError, match="turn plans"):
        release._prepare(old, tmp_path / "best.pt", sides=True)


def test_probe_seeds_are_fresh():
    pytest.importorskip("torch")
    if not (HARD / "hard.npz").exists():
        pytest.skip("needs v11a-turns")
    import side_moves as tool
    used = [int(x.replace("_", "")) for path in (ROOT / "tools").glob("*.py") if path.name != "side_moves.py"
            for x in re.findall(r"\b\d_\d{3}_000_000_000\b", path.read_text(encoding="utf-8"))]
    assert not set(used) & set(tool.SEEDS.values())
