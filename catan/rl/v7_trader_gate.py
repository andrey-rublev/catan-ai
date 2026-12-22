"""One resumable trades-on confirmation for the frozen v7 selection."""
import argparse
from concurrent.futures import as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .evaluate import wilson
from .league import Player, export
from .trader_install import MODE, board
from .train import run_directory, save, worker_pool
from .v7 import check_ranges, save_json
from .v8_play import timing
from .v8_policy import DIGEST, SOURCE

START = 1_300_000_000_000
HEAD, PAIRED, TIMER = 1200, 600, 20
FLOOR, DEFICIT, LIMIT_MS = .25, 24, 50


def seeds(smoke: bool) -> tuple[range, range, range]:
    base = START + (1_000_000 if smoke else 0)
    h, p, t = (4, 2, 2) if smoke else (HEAD, PAIRED, TIMER)
    return (range(base, base + h), range(base + 2000, base + 2000 + p),
            range(base + 3000, base + 3000 + t))


def passed(report: dict) -> bool:
    if report["rule"]["smoke"]:
        return False
    head, candidate, control, times = (report[k] for k in ("head", "candidate", "control", "timing"))
    hard, paired, timer = seeds(False)
    return (head["seed"] == hard.start and head["games"] == 4 * HEAD
            and candidate["seed"] == control["seed"] == paired.start
            and candidate["games"] == control["games"] == 4 * PAIRED
            and times["seed"] == timer.start and times["games"] == TIMER
            and all(0 <= r["wins"] <= r["games"] for r in (head, candidate, control))
            and wilson(head["wins"], head["games"])[0] > FLOOR
            and candidate["wins"] >= control["wins"] - DEFICIT
            and all(times[k]["n"] > 0 and 0 <= times[k]["p95"] < LIMIT_MS
                    for k in ("trade", "build")))


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _inputs(source: Path, generation: int, control: Path) -> dict:
    if _digest(control) != DIGEST:
        raise ValueError("Unexpected v6a-trader SHA-256")
    code = sha256()
    package = Path(__file__).resolve().parents[1]
    for folder in ("rl", "engine", "bots"):
        for path in sorted((package / folder).rglob("*.py")):
            code.update(path.relative_to(package).as_posix().encode())
            code.update(path.read_text(encoding="utf-8").encode())
    files = ["summary.json", "selected.pt", f"{generation}/candidate.pt",
             f"{generation}/candidate.npz", "selected.npz"]
    return dict(control=DIGEST, code=code.hexdigest(), files={
        name: _digest(source / name) for name in files if (source / name).is_file()})


def _players(source: Path, out: Path, control: Path, rule: dict) -> tuple[Player, Player]:
    import torch

    generation = rule["generation"]
    selected = source / "selected.pt"
    data = torch.load(selected, map_location="cpu", weights_only=True)
    if data.get("update") != generation or not data.get("search") or data.get("trade_search"):
        raise ValueError("Unexpected v7 selection or planner")
    candidate = export(selected, out / "candidate.npz")
    frozen = source / str(generation) / "candidate.pt"
    references = [frozen.with_suffix(".npz"), source / "selected.npz"]
    if frozen.is_file():
        if _digest(frozen) != rule["frozen_sha256"]:
            raise ValueError("Frozen generation SHA-256 mismatch")
        original = export(frozen, out / "frozen.npz")
        if original.search != candidate.search:
            raise ValueError("Frozen planner mismatch")
        references.append(original.weights)
    with np.load(candidate.weights) as weights:
        for path in references:
            if path.is_file():
                with np.load(path) as other:
                    if (set(weights) != set(other)
                            or any(not np.array_equal(weights[k], other[k]) for k in weights)):
                        raise ValueError(f"Selected tensors differ from {path}")
    return candidate, export(control, out / "control.npz")


def _play(players: tuple[Player, Player], seed: int, hard: bool, path: Path, lock: str) -> dict:
    row = dict(board(players, seed, hard), rule_sha256=lock)
    save_json(row, path)
    return row


def _score(rows: dict, field: range, index: int) -> dict:
    games = [rows[s]["winners"][index] for s in field]
    seats = [sum(g[p] == p for g in games) for p in range(4)]
    n, wins = len(field) * 4, sum(seats)
    return dict(seed=field.start, games=n, wins=wins, seats=seats, rate=wins/n,
                draws=sum(g.count(None) for g in games), interval=list(wilson(wins, n)))


def _matches(out: Path, players: tuple[Player, Player], workers: int, smoke: bool) -> dict:
    hard, paired, timer = seeds(smoke)
    lock = _digest(out / "rule.json")
    journal = out / "boards"
    journal.mkdir(exist_ok=True)
    rows, todo = {}, {}
    for seed in (*hard, *paired):
        path = journal / f"{seed}.json"
        if not path.exists():
            todo[seed] = path
            continue
        row = json.loads(path.read_bytes())
        if (row["rule_sha256"] != lock or row["seed"] != seed
                or len(row["winners"]) != (1 if seed in hard else 2)
                or any(len(g) != 4 or any(w not in (None, 0, 1, 2, 3) for w in g)
                       for g in row["winners"])):
            raise ValueError(f"Invalid board journal entry {seed}")
        rows[seed] = row

    print(f"{len(rows)} boards saved, {len(todo)} remaining", flush=True)
    start = perf_counter()
    with worker_pool(workers) as pool:
        jobs = [pool.submit(_play, players, s, s in hard, path, lock) for s, path in todo.items()]
        for job in as_completed(jobs):
            row = job.result()
            rows[row["seed"]] = row
            if len(rows) % 20 == 0 or smoke:
                print(len(rows), "boards", round(perf_counter()-start, 2), "s", flush=True)
    seconds = perf_counter() - start
    path = out / "timing.json"
    if not path.exists():
        # None selects the released selective negotiator with this player's planner.
        with worker_pool(1) as pool:
            times = pool.submit(timing, players[0], None, timer.start, len(timer)).result()
        save_json(dict(times, rule_sha256=lock), path)
    times = json.loads(path.read_bytes())
    if times["rule_sha256"] != lock:
        raise ValueError("Timing rule changed")
    return dict(head=_score(rows, hard, 0), candidate=_score(rows, paired, 0),
                control=_score(rows, paired, 1), timing=times, last_match_seconds=seconds,
                new_boards=len(todo), cpu_seconds=sum(row["cpu"] for row in rows.values()))


def _checkpoint(source: Path, out: Path, report: dict) -> str:
    import torch
    from .model import load_model

    if not passed(report):
        raise ValueError("Promotion denied")
    data = torch.load(source / "selected.pt", map_location="cpu", weights_only=True)
    pending = out / "best.pending"
    save(dict(data, trade_search=MODE, metrics=report), pending)
    model = load_model(pending)
    if (model.trade_search != MODE or asdict(model.search) != report["rule"]["search"]
            or any(not torch.equal(v, data["model"][k]) for k, v in model.state_dict().items())):
        raise ValueError("Trader checkpoint failed round trip")
    dest = out / "best.pt"
    pending.replace(dest)
    return _digest(dest)


def run_gate(run: str, workers: int, smoke: bool = False, root: Path = Path(".")) -> dict:
    run_directory(root, run)
    source = root / "runs" / run
    out = source.with_name(run + ("-trader-smoke" if smoke else "-trader"))
    result, spec = out / "result.json", out / "rule.json"
    if result.exists():
        return json.loads(result.read_bytes())
    summary = json.loads((source / "summary.json").read_bytes())
    generation, prior = summary["selected"], summary["confirmation"]["passed"]
    if type(generation) is not int or generation < 0 or type(prior) is not bool:
        raise ValueError("Invalid v7 summary")
    out.mkdir(exist_ok=True)
    # Only derived exports can precede the rule. Rebuild them after a power loss.
    scratch = {"rule.json.tmp", "result.json.tmp"} | {
        name + suffix for name in ("candidate", "control", "frozen") for suffix in (".npz", ".tmp")}
    if not spec.exists() and any(p.name not in scratch for p in out.iterdir()):
        raise ValueError("Missing rule for existing output")
    rule = dict(run=run, generation=generation, v7_passed=prior, smoke=smoke)
    if generation == 0:
        if spec.exists():
            raise ValueError("Inputs changed")
        report = dict(rule=rule, skipped=True, passed=False, reason="Generation 0")
        save_json(report, result)
        return report

    control = root / SOURCE
    hashes = _inputs(source, generation, control)
    previous = json.loads(spec.read_bytes()) if spec.exists() else None
    if previous is not None and previous["hashes"] != hashes:
        raise ValueError("Gate inputs changed")
    if "screens" in summary and not any(
            s["generation"] == generation and s["sha256"] == summary["sha256"]
            for s in summary["screens"]):
        raise ValueError("Frozen generation does not match the v7 screen")
    check_ranges([*seeds(False), *seeds(True)])
    hard, paired, timer = seeds(smoke)
    rule.update(hashes=hashes, frozen_sha256=summary["sha256"], player_trades=True,
                trade_search=MODE, rotations=[0, 1, 2, 3],
                head=dict(seed=hard.start, boards=len(hard), opponent="v6a-trader",
                          wilson95_lower_gt=FLOOR),
                paired=dict(seed=paired.start, boards=len(paired), opponent="heuristic",
                            max_deficit=DEFICIT),
                timing=dict(seed=timer.start, games=len(timer), pinned_cores=1,
                            trade_p95_ms_lt=LIMIT_MS, build_p95_ms_lt=LIMIT_MS))
    players = _players(source, out, control, rule)
    rule.update(search=asdict(players[0].search), control_search=asdict(players[1].search))
    if previous is None:
        save_json(rule, spec)
    elif previous != rule:
        raise ValueError("Gate rule changed")
    report = dict(rule=rule, skipped=False, **_matches(out, players, workers, smoke))
    if hashes != _inputs(source, generation, control) or json.loads(spec.read_bytes()) != rule:
        raise ValueError("Gate inputs changed")
    report["passed"] = passed(report)
    if report["passed"]:
        report["checkpoint_sha256"] = _checkpoint(source, out, report)
    save_json(report, result)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_gate(args.run, args.workers, args.smoke), indent=2))


if __name__ == "__main__":
    main()
