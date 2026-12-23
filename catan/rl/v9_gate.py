"""Trades-on rotations, frozen finalists and resumable confirmation."""
from concurrent.futures import Executor
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from .evaluate import wilson
from .league import Player, export
from .trader_install import MODE, board
from .train import save, worker_pool
from .v7 import STRIDE, _digest, _read, save_json
from .v7_trader_gate import DEFICIT, FLOOR, HEAD, LIMIT_MS, PAIRED, TIMER, _play, _score
from .v8_play import timing

SCREEN, HARD, MEDIUM, CLOCK = (i * 10**9 for i in (1450, 1460, 1461, 1462))


def field(pool: Executor, players: tuple[Player, Player], seed: int, games: int,
          *, paired: bool = False, journal: Path | None = None, lock: str = "") -> dict:
    start = perf_counter()
    seeds = range(seed, seed + games//4)
    rows, jobs = {}, {}
    for s in seeds:
        if journal is None:
            jobs[s] = pool.submit(board, players, s, not paired)
            continue
        path = journal / f"{s}.json"
        if path.exists():
            rows[s] = _read(path)
        else:
            jobs[s] = pool.submit(_play, players, s, not paired, path, lock)
    for s, job in jobs.items():
        rows[s] = job.result()
    for s, row in rows.items():
        if (row["seed"] != s or (journal and row["rule_sha256"] != lock)
                or len(row["winners"]) != 1 + paired
                or any(len(g) != 4 or any(w not in (None, 0, 1, 2, 3) for w in g)
                       for g in row["winners"])):
            raise ValueError(f"Invalid board {s}")
    result = _score(rows, seeds, 0)
    if paired:
        result["control"] = _score(rows, seeds, 1)
    return dict(result, seconds=perf_counter()-start)


def passed(report: dict, smoke: bool) -> bool:
    if smoke:
        return False
    hard, medium, control, times = (report[k] for k in ("champion", "heuristic", "control", "timing"))
    return (hard["seed"] == HARD and hard["games"] == 4 * HEAD
            and medium["seed"] == control["seed"] == MEDIUM
            and medium["games"] == control["games"] == 4 * PAIRED
            and times["seed"] == CLOCK and times["games"] == TIMER
            and all(0 <= r["wins"] <= r["games"] for r in (hard, medium, control))
            and wilson(hard["wins"], hard["games"])[0] > FLOOR
            and medium["wins"] >= control["wins"] - DEFICIT
            and all(times[k]["n"] > 0 and 0 <= times[k]["p95"] < LIMIT_MS
                    for k in ("trade", "build")))


def freeze(logs: Path, state: dict) -> list[dict]:
    """Average only retained, non-rejected EMAs. Deduplicate identical recipes."""
    import torch

    last = state["current"]
    checked = [r for r in state["rows"] if r["accepted"]]
    choices = {"last": [last]} if last else {}
    if checked:
        late = sorted({last, *(r["generation"] for r in checked[-3:])})
        if len(late) > 1:
            choices["average"] = late
        best = max(checked, key=lambda r: (r["gate"]["rate"], r["generation"]))
        if best["generation"] != last:
            choices["checked"] = [best["generation"]]
    finalists = []
    for name, generations in choices.items():
        sources = [logs / str(n) / "candidate.pt" for n in generations]
        data = [torch.load(p, map_location="cpu", weights_only=True) for p in sources]
        checkpoint = {k: data[-1][k] for k in ("hidden", "arch", "search", "update")}
        model = data[-1]["model"]
        if len(data) > 1:
            model = {k: torch.stack([d["model"][k] for d in data]).mean(0) for k in model}
        path = logs / f"{name}.pt"
        save(dict(checkpoint, model=model, trade_search=MODE), path)
        finalists.append(dict(name=name, generations=generations, sha256=_digest(path)))
    return finalists


def copy_frozen(source: Path, dest: Path, digest: str) -> None:
    tmp = dest.with_suffix(".pending")
    copyfile(source, tmp)
    if _digest(tmp) != digest:
        raise ValueError("Frozen checkpoint changed")
    tmp.replace(dest)


def evaluate(pool: Executor, logs: Path, state: dict, champion: Player, offset: int,
             screen_games: int, smoke: bool) -> None:
    progress = logs / "progress.json"
    screens = state["screens"]
    for i, item in enumerate(state["finalists"]):
        if i < len(screens):
            continue
        path = logs / (item["name"] + ".pt")
        if _digest(path) != item["sha256"]:
            raise ValueError("Finalist changed")
        player = export(path, path.with_suffix(".npz"))
        score = field(pool, (player, champion), SCREEN + offset + i*STRIDE, screen_games)
        screens.append(dict(item, **score))
        save_json(state, progress)
    selected = logs / "selected.pt"
    if "selected" not in state:
        winner = max(screens, key=lambda r: r["wins"])
        copy_frozen(logs / (winner["name"] + ".pt"), selected, winner["sha256"])
        state.update(selected=winner["name"], sha256=winner["sha256"])
        save_json(state, progress)
    if _digest(selected) != state["sha256"]:
        raise ValueError("Selection changed")
    player = export(selected, selected.with_suffix(".npz"))
    journal = logs / "boards"
    journal.mkdir(exist_ok=True)
    confirm = state.setdefault("confirmation", {})
    for key, base, boards in (("champion", HARD, HEAD), ("heuristic", MEDIUM, PAIRED)):
        if key in confirm:
            continue
        score = field(pool, (player, champion), base + offset, 4 if smoke else boards*4,
                      paired=key == "heuristic", journal=journal, lock=state["sha256"])
        if "control" in score:
            confirm["control"] = score.pop("control")
        confirm[key] = score
        save_json(state, progress)


def finish(logs: Path, state: dict, offset: int, smoke: bool) -> dict:
    confirm = state["confirmation"]
    selected = logs / "selected.pt"
    if _digest(selected) != state["sha256"]:
        raise ValueError("Selection changed")
    if "timing" not in confirm:
        player = export(selected, selected.with_suffix(".npz"))
        with worker_pool(1) as pool:
            confirm["timing"] = pool.submit(timing, player, None, CLOCK+offset, 2 if smoke else TIMER).result()
        save_json(state, logs / "progress.json")
    confirm["passed"] = passed(confirm, smoke)
    if confirm["passed"]:
        copy_frozen(selected, logs / "best.pt", state["sha256"])
    rows = state["rows"]
    final = sum(r["seconds"] for r in state["screens"] + list(
        confirm[k] for k in ("champion", "heuristic", "timing")))
    checks = sum(r["gate"]["seconds"] for r in rows if r["gate"])
    result = dict(state, generations=len(rows), training_seconds=rows[-1]["elapsed"],
                  elapsed=rows[-1]["elapsed"]+final, match_seconds=checks+final,
                  checkpoint="best.pt" if confirm["passed"] else None, published=False, smoke=smoke)
    save_json(state, logs / "progress.json")
    save_json(result, logs / "summary.json")
    return result
