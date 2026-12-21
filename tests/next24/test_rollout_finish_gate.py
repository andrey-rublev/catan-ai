import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from catan.bots import HeuristicBot
from catan.engine import Game
from catan.rl import rollout_finish as audit
from catan.rl.evaluate import wilson
from catan.rl.model import PolicyValue, load_model


@pytest.fixture
def report() -> dict:
    def field(rival: str, games: int, seed: int, wins: int) -> dict:
        return dict(field=["candidate"] + [rival] * 3, games=games, seed=seed,
                    table=dict(candidate=dict(seats=games, wins=wins)))

    def timing(seed: int) -> dict:
        return dict(seed=seed, games=20, choices=1000, p95=49.99)

    rows = {k: dict(search=asdict(p), latency_ms=timing(audit.SCREEN_SEED + 320),
                    **field("champion", 320, audit.SCREEN_SEED, 80))
            for k, p in audit.PRESETS.items()}
    seed = audit.CONFIRM_SEED
    return dict(screen=rows, selected="rollout_12", search=asdict(audit.PRESETS["rollout_12"]),
                champion=field("champion", 2400, seed, 642),
                heuristic=field("heuristic", 2400, seed, 1104),
                latency_ms=timing(seed + 2400), passed=True)


def test_screen_ties_speed_and_missing_data(report: dict) -> None:
    rows = report["screen"]
    assert audit.select(dict(reversed(list(rows.items())))) == "rollout_12"
    rows["rollout_36"]["table"]["candidate"]["wins"] += 1
    assert audit.select(rows) == "rollout_36"
    assert not audit.passed(report)
    rows["rollout_36"]["latency_ms"]["p95"] = 50
    assert audit.select(rows) == "rollout_12"
    rows["rollout_12"]["latency_ms"]["p95"] = 51
    assert audit.select(rows) == "rollout_36"
    rows["rollout_12"]["seed"] += 1
    with pytest.raises(ValueError):
        audit.select(rows)
    del rows["rollout_12"]
    with pytest.raises(ValueError):
        audit.select(rows)


@pytest.mark.parametrize("fault", ["champion", "heuristic", "speed", "seed", "opponents",
                                   "trades", "search", "rotations"])
def test_gate_recomputes_from_counts(report: dict, fault: str) -> None:
    assert audit.passed(report)
    if fault in ("champion", "heuristic"):
        report[fault]["table"]["candidate"]["wins"] -= 1
    elif fault == "speed":
        report["latency_ms"]["p95"] = 50
    elif fault == "seed":
        for key in ("champion", "heuristic", "latency_ms"):
            report[key]["seed"] += 1
    elif fault == "opponents":
        report["champion"]["field"][1] = "heuristic"
    elif fault == "trades":
        report["heuristic"]["player_trades"] = True
    elif fault == "search":
        report["search"] = asdict(audit.BASE)
    elif fault == "rotations":
        report["champion"]["table"]["candidate"]["seats"] -= 1
    assert not audit.passed(report)


def test_safe_install(report: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, dest = tmp_path / "champion.pt", tmp_path / "new"
    monkeypatch.setattr(audit, "SOURCE", source)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    weights = PolicyValue(8).state_dict()
    torch.save(dict(hidden=8, model=weights, search=asdict(audit.BASE)), source)
    with pytest.raises(ValueError):
        audit.install(report | {"champion_sha256": "wrong"})
    report["champion_sha256"] = sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        audit.install(report | {"selected": "rollout_36"})
    assert not dest.exists()
    audit.install(report)
    path = dest / "best.pt"
    model = load_model(path)
    assert model.search == audit.PRESETS["rollout_12"]
    assert all(torch.equal(weights[k], tensor) for k, tensor in model.state_dict().items())
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.install(report)
    assert path.read_bytes() == saved


def test_shared_prefix_matches_independent_rotations() -> None:
    class LastMove:
        def act(self, game: Game, moves: list[int]) -> int:
            return moves[-1]

    candidate, champion = LastMove(), HeuristicBot()
    for seed in (73, 94):
        expected = []
        for seat in range(4):
            game = Game.new(seed=seed)
            while not game.is_over:
                actor = candidate if game.current_player == seat else champion
                game.step(actor.act(game, game.legal_actions()))
            expected.append(game.winner)
        assert audit.rotations(seed, candidate, champion) == expected


def test_recorded_confirmation() -> None:
    docs = Path(__file__).resolve().parents[2] / "docs"
    frozen = json.loads((docs / "rollout_finish_frozen.json").read_text(encoding="utf-8"))
    result = json.loads((docs / "rollout_finish.json").read_text(encoding="utf-8"))
    assert frozen == {key: result[key] for key in frozen}
    assert audit.select(frozen["screen"]) == frozen["selected"] == "rollout_12"
    assert frozen["search"] == asdict(audit.PRESETS["rollout_12"])
    for name, wins in (("champion", 610), ("heuristic", 1221)):
        field = result[name]
        row = field["table"]["candidate"]
        assert field["field"] == ["candidate"] + [name] * 3
        assert field["seed"] == 9_100_000_000 and field["draws"] == 0
        assert field["games"] == row["seats"] == 2400 and row["wins"] == wins
        assert row["rate"] == wins / 2400
        assert (row["low"], row["high"]) == pytest.approx(wilson(wins, 2400))
    timing = result["latency_ms"]
    assert timing["seed"] == 9_100_002_400 and timing["games"] == 20
    assert timing["choices"] == 936 and timing["p95"] >= 50
    assert audit.passed(result) is result["passed"] is False
