"""Synthetic coefficients and disjoint boards. No strength measurements."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.engine import Game
from catan.rl import native, portable, release_gate as gate
from catan.rl.agent import NeuralBot
from catan.rl.league import Player
from catan.rl.next63 import DraftOpener, features
from catan.rl.offer_mixed import MixedOfferSearch
from catan.rl.search import JudgedOpeningSearch, SearchBot, load_config
from catan.rl.trading import room_moves
from tools import next63

SEED = 2_711_000_000_000
COEFFICIENTS = [(-1)**i * (i + 1) / 100 for i in range(40)]


@pytest.fixture(scope="module")
def hard() -> Path:
    if not next63.CHECKPOINT.exists():
        pytest.skip("Requires v11a-both")
    return next63.CHECKPOINT


@pytest.fixture(scope="module")
def candidate(hard: Path, tmp_path_factory: pytest.TempPathFactory) -> Player:
    dest = tmp_path_factory.mktemp("draft") / "best.pt"
    return gate._prepare(hard, dest, draft=COEFFICIENTS)


def test_round_trip(candidate: Player) -> None:
    path = candidate.weights
    checkpoint = path.with_suffix(".pt")
    search = torch.load(checkpoint, map_location="cpu", weights_only=True)["search"]
    assert asdict(candidate.search) == search
    assert load_config(search) == candidate.search
    assert search["draft_coefficients"] == tuple(COEFFICIENTS)
    # The previous Torch loader would pass the unknown key to this constructor.
    with pytest.raises(TypeError, match="draft_coefficients"):
        JudgedOpeningSearch(**search)
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    assert manifest["version"] == 3
    assert manifest["search"]["draft_coefficients"] == COEFFICIENTS
    for planner in (NeuralBot(checkpoint).planner, portable.PortableBot(path, trades=False).planner,
                    SearchBot(checkpoint), gate._CachedTrader(candidate).planner):
        assert isinstance(planner.opener, DraftOpener)
        assert planner.opener.weights is planner.main_policy
        assert planner.opener.forecast_values is planner.weights
        np.testing.assert_array_equal(planner.opener.coefficients, COEFFICIENTS)


def test_every_setup_action(hard: Path, candidate: Player, tmp_path: Path) -> None:
    path = tmp_path / "reference.npz"
    portable.export(hard, path)
    reference = next63.bot(path, tuple(COEFFICIENTS))
    bots = (NeuralBot(candidate.weights.with_suffix(".pt"), trades=True),
            portable.PortableBot(candidate.weights), gate._CachedTrader(candidate))
    for seed in range(SEED, SEED + 3):
        game = Game.new(seed=seed, player_trades=True)
        for _ in range(16):
            assert not game.state.turn
            moves = room_moves(game)
            expected = reference.act(game, moves)
            for bot in bots:
                assert bot.act(game, moves) == expected
            game.step(expected)
        assert features(game.state.public_view(0)).shape == (4, len(COEFFICIENTS))


@pytest.mark.parametrize("name,version", [("v7a-turns", 1), ("v11a-both", 2)])
def test_legacy_bytes(name: str, version: int, tmp_path: Path) -> None:
    source = Path("checkpoints") / name / "best.pt"
    if not source.exists():
        pytest.skip(f"Requires {name}")
    dest = tmp_path / name / "best.pt"
    dest.parent.mkdir()
    player = gate._prepare(source, dest)
    assert dest.read_bytes() == source.read_bytes()
    assert "draft_coefficients" not in asdict(player.search)
    assert json.loads(dest.with_suffix(".json").read_bytes())["version"] == version
    for suffix in (".json", ".npz"):
        shipped = source.with_name("hard" + suffix)
        if shipped.exists():
            assert dest.with_suffix(suffix).read_bytes() == shipped.read_bytes()


@pytest.mark.parametrize("bad", [COEFFICIENTS[:-1], [float("nan")] * 40, [float("inf")] * 40,
                                 [False] * 40, ["0.5"] * 40, None])
def test_bad_vector(tmp_path: Path, bad: object) -> None:
    path = tmp_path / "match-model.json"
    path.write_text(json.dumps(dict(coefficients=bad)))
    with pytest.raises(ValueError, match="finite"):
        gate._draft(path)


def test_damaged_files(candidate: Player, tmp_path: Path) -> None:
    pt = candidate.weights.with_suffix(".pt")
    data = torch.load(pt, map_location="cpu", weights_only=True)
    data.pop("values")
    torch.save(data, tmp_path / "broken.pt")
    with pytest.raises(ValueError, match="value network"):
        NeuralBot(tmp_path / "broken.pt")
    path = tmp_path / "broken.npz"
    path.write_bytes(candidate.weights.read_bytes())
    meta = json.loads(candidate.weights.with_suffix(".json").read_bytes())
    search = meta["search"]
    for edit in (dict(version=2), dict(search={k: v for k, v in search.items() if k != "draft_coefficients"}),
                 dict(search=search | dict(judged=False)), dict(search=search | dict(draft_coefficients=[]))):
        path.with_suffix(".json").write_text(json.dumps(meta | edit))
        with pytest.raises(ValueError):
            portable.PortableBot(path)


def test_requires_judged_opener(hard: Path, tmp_path: Path) -> None:
    data = torch.load(hard, map_location="cpu", weights_only=True)
    data["search"].pop("judged")
    torch.save(data, tmp_path / "plain.pt")
    with pytest.raises(ValueError, match="judged openings"):
        gate._prepare(tmp_path / "plain.pt", tmp_path / "bad.pt", draft=COEFFICIENTS)
    with pytest.raises(ValueError, match="--sides"):
        gate._prepare(hard, tmp_path / "bad.pt", draft=COEFFICIENTS, sides=True)


def test_replacement_and_gate_lock(candidate: Player, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = candidate.weights.with_suffix(".pt")
    digest = gate._digest(source)
    draft = tmp_path / "match-model.json"
    replacement = COEFFICIENTS[::-1]
    draft.write_text(json.dumps(dict(coefficients=replacement, games=123)))
    args = dict(name="synthetic", candidate=source, champion=source, candidate_sha=digest,
                champion_sha=digest, draft=draft, turns=Path("docs/turn_plans.json"),
                seed=SEED + 100, workers=1, root=tmp_path)

    def matches(out, players, workers, smoke):
        new, old = (gate._CachedTrader(player).planner for player in players)
        np.testing.assert_array_equal(new.opener.coefficients, replacement)
        np.testing.assert_array_equal(old.opener.coefficients, COEFFICIENTS)
        assert new.config.plan_final == 12 and old.config.plan_final == 48
        seed = args["seed"]
        return dict(head=dict(seed=seed, games=4800, wins=1300),
                    candidate=dict(seed=seed+2000, games=2400, wins=1200),
                    control=dict(seed=seed+2000, games=2400, wins=1200),
                    timing=dict(seed=seed+3000, games=20, trade=dict(n=1, p95=1), build=dict(n=1, p95=1)))

    monkeypatch.setattr(gate.gate, "_matches", matches)
    report = gate.run_gate(**args)
    out = tmp_path / "runs/synthetic"
    rule = json.loads((out / "rule.json").read_bytes())
    assert rule["draft"] == replacement and rule["hashes"]["draft"] == gate._digest(draft)
    assert report["passed"] and gate.run_gate(**args) == report
    planner = NeuralBot(out / "best.pt", trades=True).planner
    np.testing.assert_array_equal(planner.opener.coefficients, replacement)
    assert planner.config.plan_final == 12
    draft.write_bytes(draft.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="inputs changed"):
        gate.run_gate(**args)


@pytest.mark.skipif(native._LIB is None, reason="needs the compiled library")
def test_draft_on_a_champion_that_searches_offers(tmp_path: Path) -> None:
    """The draft changes the settlements and keeps the adaptive trade offers, in every loader."""
    source = Path("checkpoints/v11a-offers/best.pt")
    if not source.exists():
        pytest.skip("Requires v11a-offers")
    player = gate._prepare(source, tmp_path / "best.pt", draft=COEFFICIENTS)
    old = gate._prepare(source, tmp_path / "old.pt")
    assert asdict(player.search) == asdict(old.search) | dict(draft_coefficients=tuple(COEFFICIENTS))
    bots = [NeuralBot(tmp_path / "best.pt", trades=True).negotiating, portable.PortableBot(player.weights).trader,
            gate._CachedTrader(player)]
    for bot in bots:
        assert isinstance(bot.planner.opener, DraftOpener)
        assert isinstance(bot.negotiator, MixedOfferSearch)
    game = Game.new(seed=SEED + 200, player_trades=True)
    while game.state.turn < 12 and not game.is_over:
        moves = room_moves(game)
        picks = {bot.act(game, moves) for bot in bots}
        assert len(picks) == 1
        game.step(picks.pop())


def test_gate_fingerprint_covers_data_files(hard: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = gate._inputs(hard, hard, None)["code"]
    digest = gate._digest
    monkeypatch.setattr(gate, "_digest", lambda p: "changed" if p.name == "offer_mixed.json" else digest(p))
    assert gate._inputs(hard, hard, None)["code"] != before
