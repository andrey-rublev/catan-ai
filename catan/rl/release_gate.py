"""Resumable four-seat release check for two hash-pinned trader checkpoints."""
import argparse
from dataclasses import asdict, fields
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import portable, trader_install, v7_trader_gate as gate, v8_play
from .league import Player
from .rollout import Weights, check_values
from .search import JointSearch, JudgedOpeningSearch, OpeningSearch, SideSearch, TurnSearch, load_config
from .trading import TradeBot
from .train import run_directory, save
from .trader_install_config import trade_settings
from .v7 import save_json
from .v7_trader_gate import _digest, _play
from .v8_policy import DIGEST, PLAN, TRADE
from .v8_protocol import freeze

START = 1_700_000_000_000
SMOKE = 1_700_100_000_000
SLOWER = 1.9  # with --shared: the candidate's largest p95 in times the champion's


def _selection(folder: Path) -> dict:
    # Same freeze as tuned_install, but confirmation is evidence, not a prerequisite.
    summary = json.loads((folder / "summary.json").read_bytes())
    selected = json.loads((folder / "selected.json").read_bytes())
    index, code = summary["selected"], summary["code_sha256"]
    passed = summary["confirmation"]["passed"]
    point = selected["point"]
    if (summary.get("smoke") or type(passed) is not bool or summary["source_sha256"] != DIGEST
            or type(index) is not int or not 0 <= index < len(summary["finalists"])
            or not re.fullmatch("[0-9a-f]{64}", code) or not isinstance(point, dict)
            or any(type(v) not in (int, float) for v in point.values())):
        raise ValueError("Invalid v8 selection")
    expected = freeze(point, code)
    if (summary["sha256"] != expected["sha256"]
            or any(json.dumps(r, sort_keys=True) != json.dumps(expected, sort_keys=True)
                   for r in (selected, summary["finalists"][index]))):
        raise ValueError("Frozen v8 selection or hash mismatch")
    return dict(selected=expected, passed=passed)


def _turns(path: Path) -> dict:
    """Frozen whole-turn search settings, such as docs/turn_plans.json. They change nothing else."""
    values = json.loads(path.read_bytes())
    names = {f.name for f in fields(TurnSearch)} - {f.name for f in fields(JointSearch)} - {"turns"}
    if (not isinstance(values, dict) or set(values) != names
            or any(type(values[k]) is not (float if k in ("plan_errors", "plan_lead") else int) for k in names)):
        raise ValueError("Expected every turn plan setting and nothing else")
    return values


def _opening(path: Path) -> dict:
    """Frozen opening settings, such as docs/openings.json, for a candidate with turn plans."""
    values = json.loads(path.read_bytes())
    names = {"balanced_opening", "finalists", "first_forecasts", "later_forecasts"}
    if (not isinstance(values, dict) or set(values) != names or values["balanced_opening"] != "rival_blend"
            or any(type(values[k]) is not int for k in names - {"balanced_opening"})):
        raise ValueError("Expected every opening setting and nothing else")
    return values


def _values(path: Path) -> Weights:
    """A separate value network, such as the one of tools/hard_values.py."""
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _draft(path: Path) -> list[float]:
    from .next63 import check_coefficients
    model = json.loads(path.read_bytes())
    return list(check_coefficients(model.get("coefficients") if isinstance(model, dict) else None))


def _inputs(candidate: Path, champion: Path, settings: Path | None, turns: Path | None = None,
            opening: Path | None = None, values: Path | None = None, draft: Path | None = None,
            offers: bool = False, offers2: bool = False, offers3: bool = False) -> dict:
    package = Path(__file__).resolve().parents[1]
    code = sha256()
    for folder in ("rl", "engine", "bots"):
        for path in sorted(p for kind in ("*.py", "*.c") for p in (package / folder).rglob(kind)):
            code.update(path.relative_to(package).as_posix().encode())
            code.update(path.read_text(encoding="utf-8").encode())
    # A checkpoint can ask for these by itself, without --offers or --offers2.
    for path in sorted(p for kind in ("*.json", "*.npz") for p in (package / "rl").glob(kind)):
        code.update(path.name.encode())
        code.update(_digest(path).encode())
    hashes = dict(candidate=_digest(candidate), champion=_digest(champion), code=code.hexdigest())
    if settings:
        hashes.update({name: _digest(settings / name) for name in ("summary.json", "selected.json")})
    if turns:
        hashes["turns"] = _digest(turns)
    if opening:
        hashes["opening"] = _digest(opening)
    if values:
        hashes["values"] = _digest(values)
    if draft:
        hashes["draft"] = _digest(draft)
    if offers or offers2 or offers3:
        from .offers import RANKER, REPLIES
        from .offer_mixed import MIXED
        hashes.update(replies=_digest(MIXED if offers2 or offers3 else REPLIES), ranker=_digest(RANKER))
    return hashes


def _same(saved: dict | None, loaded: Weights | None) -> bool:
    if saved is None or loaded is None:
        return saved is loaded
    return saved.keys() == loaded.keys() and all((saved[k].numpy() == loaded[k]).all() for k in saved)


def _prepare(source: Path, dest: Path, selection: dict | None = None, turns: dict | None = None,
             opening: dict | None = None, values: Weights | None = None, sides: bool = False,
             judged: bool = False, draft: list[float] | None = None, offers: bool = False,
             offers2: bool = False, offers3: bool = False, rounds: int | None = None, limit: int | None = None) -> Player:
    """Validate the released input and both app loaders before any games."""
    import torch
    from .agent import NeuralBot

    data = torch.load(source, map_location="cpu", weights_only=True)
    if NeuralBot(source, trades=True).negotiating is None:
        raise ValueError("Expected a released trader")
    if draft is not None or "draft_coefficients" in data["search"]:
        if selection or opening or judged or sides:
            raise ValueError("A draft model cannot be combined with --settings, --opening, --judged or --sides")
        if not data["search"].get("judged") or not data.get("values"):
            raise ValueError("--draft needs a candidate with judged openings and a value network")
    if draft is not None:
        data["search"] = asdict(load_config(data["search"] | {"draft_coefficients": draft}))
    if selection:
        params = selection["parameters"]
        data["search"] = asdict(JointSearch(**(data["search"] | {k: params[k] for k in PLAN})))
        data["trade_search"] = "tuned"
        data["trade_settings"] = {"version": 1, **{k: params[k] for k in TRADE}}
        data["metrics"] = {"v8": selection}
    if turns:
        data["search"] = asdict(load_config(data["search"] | turns | {"turns": True}))
        data["metrics"] = (data.get("metrics") or {}) | {"turns": turns}
    if judged and not (opening and (values or data.get("values"))):
        raise ValueError("--judged needs --opening and a candidate with a value network")
    if opening:
        if not data["search"].get("turns"):
            raise ValueError("--opening needs a candidate with turn plans")
        kind = JudgedOpeningSearch if judged else OpeningSearch
        data["search"] = asdict(kind(**(data["search"] | opening)))
        data["metrics"] = (data.get("metrics") or {}) | {"opening": opening} | ({"judged": True} if judged else {})
    if sides:
        if not data["search"].get("turns") or data["search"].get("openings"):
            raise ValueError("--sides needs a candidate with turn plans and the usual opening")
        data["search"] = asdict(SideSearch(**(data["search"] | {"sides": True})))
        data["metrics"] = (data.get("metrics") or {}) | {"sides": True}
    if values:
        check_values(values, {k: v.numpy() for k, v in data["model"].items()})
        data["values"] = {k: torch.from_numpy(v) for k, v in values.items()}
        data["metrics"] = (data.get("metrics") or {}) | {"values": True}
    if offers or offers2 or offers3:
        from . import native
        mode = "offers3" if offers3 else "offers2" if offers2 else "offers"
        if offers + offers2 + offers3 > 1 or selection or data["trade_search"] not in ("selective", "offers2")[:1 + offers3] or native._LIB is None:
            raise ValueError(f"--{mode} needs a candidate with the usual negotiator, and the compiled library")
        data["trade_search"] = mode
        data["metrics"] = (data.get("metrics") or {}) | {mode: True}
    if rounds is not None:
        if type(rounds) is not int or not 1 <= rounds <= 4:
            raise ValueError("--rounds must be from 1 to 4")
        data["search"] = asdict(load_config(data["search"] | {"rounds": rounds}))
        data["metrics"] = (data.get("metrics") or {}) | {"rounds": rounds}
    if limit is not None:
        data["trade_settings"] = {"version": 2, "limit": limit}
        trade_settings(data)
        data["metrics"] = (data.get("metrics") or {}) | {"limit": limit}
    if selection or turns or opening or values or sides or offers or offers2 or offers3 or draft is not None or rounds is not None or limit is not None:
        save(data, dest)
    else:
        dest.write_bytes(source.read_bytes())
    model = NeuralBot(dest, trades=True).model
    weights = dest.with_suffix(".npz")
    portable.export(dest, weights)
    loaded = portable.PortableBot(weights, trades=True).model
    if (loaded.search != model.search or loaded.trade_search != model.trade_search
            or loaded.trade_settings != model.trade_settings
            or any(t.dtype != data["model"][k].dtype or not torch.equal(t, data["model"][k])
                   for k, t in model.state_dict().items())
            or not _same(data.get("values"), model.values) or not _same(data.get("values"), loaded.values)):
        raise ValueError("Trader round trip failed")
    return Player(weights, loaded.search)


class _CachedTrader(trader_install.CachedBot):
    def __init__(self, player: Player):
        model = portable.PortableModel(player.weights)
        weights, values = model.networks()
        TradeBot.__init__(self, weights, model.search, trade_search=model.trade_search,
                          trade_settings=model.trade_settings, values=values)
        self.cache = {}

    def act(self, game, legal_actions: list[int]) -> int:
        # A view alone cannot identify the posterior after earlier offers.
        if hasattr(self.negotiator, "observe"):
            return TradeBot.act(self, game, legal_actions)
        return super().act(game, legal_actions)


class _Seats:
    """One ``_CachedTrader`` for each seat. A shared one would forget what it learned about its rivals with each change of player."""

    def __init__(self, player: Player):
        first = _CachedTrader(player)
        adaptive = hasattr(first.negotiator, "observe")
        self.bots = [first, *(_CachedTrader(player) if adaptive else first for _ in range(3))]

    def act(self, game, legal_actions: list[int]) -> int:
        return self.bots[game.current_player].act(game, legal_actions)


# The v7 worker functions bind selective negotiation unconditionally. Override
# only their constructors inside each spawned worker, preserving board and timing logic.
def _board(players: tuple[Player, Player], seed: int, hard: bool, path: Path, lock: str) -> dict:
    with patch.object(trader_install, "CachedBot", _Seats):
        return _play(players, seed, hard, path, lock)


def _timing(player: Player, point: None, seed: int, games: int) -> dict:
    with patch.object(v8_play, "build", lambda p, _: portable.PortableBot(p.weights).trader):
        return v8_play.timing(player, point, seed, games)


def _both_timings(champion: Player, player: Player, point: None, seed: int, games: int) -> dict:
    """On a computer that other jobs slow down, a time only means something next to the champion's."""
    return _timing(player, point, seed, games) | dict(champion=_timing(champion, point, seed, games))


def _passed(report: dict) -> bool:
    if not report["rule"].get("shared"):
        return gate.passed(report)
    times = report["timing"]
    in_time = {k: times[k] | dict(p95=0. if times["champion"][k]["n"] > 0 and times[k]["p95"] <= SLOWER * times["champion"][k]["p95"] else gate.LIMIT_MS)
               for k in ("trade", "build")}
    return gate.passed(report | dict(timing=times | in_time))


def run_gate(name: str, candidate: Path, candidate_sha: str, champion: Path, champion_sha: str,
             workers: int, seed: int | None = None, settings: Path | None = None,
             smoke: bool = False, root: Path = Path("."), turns: Path | None = None,
             opening: Path | None = None, values: Path | None = None, sides: bool = False,
             judged: bool = False, draft: Path | None = None, offers: bool = False, offers2: bool = False, offers3: bool = False,
             rounds: int | None = None, limit: int | None = None, shared: bool = False) -> dict:
    run_directory(root, name)
    seed = (SMOKE if smoke else START) if seed is None else seed
    if workers < 1 or seed < 0 or (smoke and seed < SMOKE) or name.endswith("."):
        raise ValueError("Invalid workers, seed or run name")
    hashes = _inputs(candidate, champion, settings, turns, opening, values, draft, offers, offers2, offers3)
    if (hashes["candidate"], hashes["champion"]) != (candidate_sha.lower(), champion_sha.lower()):
        raise ValueError("Checkpoint SHA-256 mismatch")
    if not (settings or turns or opening or values or sides or draft or offers or offers2 or offers3 or rounds or limit) and hashes["candidate"] == hashes["champion"]:
        raise ValueError("Identical traders require --settings, --turns, --opening, --values, --sides, --draft, --offers, --offers2, --offers3, --rounds or --limit")
    v8 = _selection(settings) if settings else None
    plan = _turns(turns) if turns else None
    placing = _opening(opening) if opening else None
    judge = _values(values) if values else None
    coefficients = _draft(draft) if draft else None
    out = root / "runs" / name
    spec, result, best = out / "rule.json", out / "result.json", out / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    # Relocate the existing schedule, including the offset v7 adds in smoke mode.
    offset = gate.seeds(smoke)[0].start - gate.START
    with patch.object(gate, "START", seed - offset):
        head, paired, timer = gate.seeds(smoke)
        rule = dict(name=name, smoke=smoke, hashes=hashes, v8=v8, player_trades=True,
                    rotations=[0, 1, 2, 3],
                    head=dict(seed=head.start, boards=len(head), opponent="champion",
                              wilson95_lower_gt=gate.FLOOR),
                    paired=dict(seed=paired.start, boards=len(paired), opponent="heuristic",
                                max_deficit=gate.DEFICIT),
                    timing=dict(seed=timer.start, games=len(timer), pinned_cores=1,
                                trade_p95_ms_lt=gate.LIMIT_MS, build_p95_ms_lt=gate.LIMIT_MS))
        if plan:
            rule["turns"] = plan
        if placing:
            rule["opening"] = placing
        if judged:
            rule["judged"] = True
        if sides:
            rule["sides"] = True
        if offers:
            rule["offers"] = True
        if offers2:
            rule["offers2"] = True
        if offers3:
            rule["offers3"] = True
        if coefficients is not None:
            rule["draft"] = coefficients
        rule.update({k: v for k, v in (("rounds", rounds), ("limit", limit)) if v is not None})
        if shared:
            rule["shared"] = True
            rule["timing"] = dict(seed=timer.start, games=len(timer), pinned_cores=1, p95_in_champions_max=SLOWER)
        if spec.exists():
            if json.loads(spec.read_bytes()) != rule:
                raise ValueError("Gate inputs changed")
        elif any(p.name != "rule.json.tmp" for p in out.iterdir()):
            raise ValueError("Missing rule for existing output")
        else:
            save_json(rule, spec)
        if result.exists():
            report = json.loads(result.read_bytes())
            if (report["rule"] != rule or report["passed"] != _passed(report)
                    or (report["passed"] and _digest(best) != report["checkpoint_sha256"])):
                raise ValueError("Completed gate changed")
            return report

        with TemporaryDirectory(dir=out) as temp:
            pending = Path(temp) / "candidate.pt"
            players = (_prepare(candidate, pending, v8["selected"] if v8 else None, plan, placing, judge, sides,
                                 judged, coefficients, offers, offers2, offers3, rounds, limit),
                       _prepare(champion, Path(temp) / "champion.pt"))
            digest = _digest(pending)
            with patch.object(gate, "_play", _board), patch.object(gate, "timing", partial(_both_timings, players[1]) if shared else _timing):
                report = dict(rule=rule, **gate._matches(out, players, workers, smoke))
            if (hashes != _inputs(candidate, champion, settings, turns, opening, values, draft, offers, offers2, offers3)
                    or json.loads(spec.read_bytes()) != rule
                    or _digest(pending) != digest):
                raise ValueError("Gate inputs changed")
            report["passed"] = _passed(report)
            if report["passed"]:
                # A copy, because a file moved out of a temporary folder stays closed to other programs on Windows.
                copy = best.with_suffix(".tmp")
                copy.write_bytes(pending.read_bytes())
                copy.replace(best)
                report["checkpoint_sha256"] = digest
            save_json(report, result)
            return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    for side in ("candidate", "champion"):
        parser.add_argument("--" + side, required=True, type=Path)
        parser.add_argument("--" + side + "-sha", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--turns", type=Path, help="JSON file with whole-turn search settings")
    parser.add_argument("--opening", type=Path, help="JSON file with opening settings")
    parser.add_argument("--values", type=Path, help="NPZ file with a separate value network")
    parser.add_argument("--draft", type=Path, help="next63 match-model.json for a judged opener")
    parser.add_argument("--judged", action="store_true", help="let the value network judge the ends of opening forecasts")
    parser.add_argument("--sides", action="store_true", help="compare robber targets and discards by rollouts")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offers", action="store_true", help="find trade offers by search (docs/offers.md)")
    modes.add_argument("--offers2", action="store_true", help="mixed-rival offer search (docs/offers2.md)")
    modes.add_argument("--offers3", action="store_true", help="wider mixed-rival offer search (docs/wide_offers.md)")
    parser.add_argument("--rounds", type=int, help="rounds played before a position is judged")
    parser.add_argument("--limit", type=int, help="points from which on a player is left out of trades")
    parser.add_argument("--shared", action="store_true", help="other jobs use this computer: compare thinking time with the champion's")
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run_gate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
