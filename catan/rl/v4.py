"""Expert iteration with a gated champion and held-out final tournaments."""
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import Executor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import yaml

from .expert import Sampling, generate, learn
from .league import Player, export, match
from .search import SearchConfig
from .train import run_directory, save, save_json, worker_pool

TRAIN = 11_000_000_000
GATE = 21_000_000_000
SELECT = 31_000_000_000
CONFIRM = 41_000_000_000
STRIDE = 1_000_000


def _seed(cfg: dict, base: int, generation: int = 0) -> int:
    return base + generation * STRIDE + (0 if cfg["publish"] else 50_000_000_000)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate(report: dict) -> dict:
    return report["table"]["candidate"]


def passed(report: dict) -> bool:
    return _candidate(report)["low"] > .25


def qualified(pair: dict) -> bool:
    return passed(pair["v3a"]) and _candidate(pair["heuristic"])["rate"] >= .42


def _csv(logs: Path, rows: list[dict]) -> None:
    if rows:
        tmp = logs / "generations.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(logs / "generations.csv")


def stop(cfg: dict, rows: list[dict], elapsed: float) -> bool:
    """Reserve time for the full shortlist using measured gate costs."""
    if not rows:
        return False
    next_cost = max(row["seconds"] for row in rows[-3:])
    # The first gate includes three legacy rollout bots, as does selection.
    per_game = max(rows[0]["gate_seconds"], rows[-1]["gate_seconds"]) / cfg["gate_games"]
    reserve = 8 * cfg["final_games"] * per_game
    return (len(rows) >= cfg["generations"] or
            elapsed + next_cost + reserve >= 3600 * cfg["hours"])


def _final(pool: Executor, cfg: dict, logs: Path, players: dict[str, Player],
           state: dict, directory: Path, serving: SearchConfig) -> dict:
    accepted = [r["generation"] for r in state["rows"] if r["accepted"]]
    shortlist = accepted[-3:]
    if not shortlist and not cfg["publish"]:
        # Exercise both tournaments in a tiny smoke run even if every gate failed.
        shortlist = [len(state["rows"])]

    def tournament(n: int, seed: int, stage: str) -> dict:
        players["candidate"] = Player(logs / f"gen-{n}.npz", serving)
        pair = {}
        for rival in ("v3a", "heuristic"):
            report = logs / f"{stage}-{n}-{rival}.json"
            if not report.exists():
                print(f"{stage} generation={n} vs {rival}", flush=True)
                result = match(pool, cfg["workers"], players, ["candidate"] + [rival] * 3,
                               cfg["final_games"], seed)
                save_json(result, report)
            pair[rival] = _read(report)
        return pair

    selection = {str(n): tournament(n, _seed(cfg, SELECT), "select") for n in shortlist}
    winner, confirmation = None, {}
    if shortlist:
        def rank(n: int) -> tuple:
            pair = selection[str(n)]
            return (qualified(pair), _candidate(pair["v3a"])["rate"],
                    _candidate(pair["heuristic"])["rate"])

        winner = max(shortlist, key=rank)
        save_json(dict(winner=winner, selection=selection), logs / "selection.json")
        confirmation = tournament(winner, _seed(cfg, CONFIRM), "confirm")
    publish = bool(cfg["publish"] and winner in accepted and
                   qualified(selection[str(winner)]) and qualified(confirmation))
    summary = dict(published=publish, accepted=accepted, selected=winner,
                   smoke=not cfg["publish"],
                   selection=selection, confirmation=confirmation, search=asdict(serving),
                   training_seconds=state["elapsed"], generations=len(state["rows"]))
    if publish:
        import torch
        directory.mkdir(parents=True, exist_ok=True)
        data = torch.load(logs / f"gen-{winner}.pt", map_location="cpu", weights_only=True)
        save_json(summary, directory / "best.json")
        save({**data, "metrics": summary}, directory / "best.pt")
    save_json(summary, logs / "summary.json")
    print(f"Selected={winner} published={publish}", flush=True)
    return summary


def pipeline(cfg: dict, run: str, root: Path = Path(".")) -> dict:
    import torch
    directory = run_directory(root, run)
    if run.rstrip(".").lower() in ("v3a", "v2a", "full-v1") or run.endswith("."):
        raise ValueError("Reserved run name")
    sampling = Sampling(**{**cfg["sampling"], "search": SearchConfig(**cfg["sampling"]["search"])})
    serving = SearchConfig(**cfg["serving"])
    if not (0 < cfg["generations"] < 10000 and 0 < sampling.games <= STRIDE
            and min(cfg["window"], sampling.shard, cfg["workers"], cfg["hours"],
                    serving.worlds, sampling.search.worlds) > 0):
        raise ValueError("Invalid training budget")
    for key, minimum in (("gate_games", 800), ("final_games", 2000)):
        if cfg[key] % 4 or not (minimum if cfg["publish"] else 4) <= cfg[key] <= STRIDE:
            raise ValueError(f"Invalid {key}")
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    sources = {k: root / "checkpoints" / k / "best.pt" for k in ("v2a", "v3a")}
    manifest = logs / "v4.json"
    spec = dict(cfg=cfg, hashes={k: hashlib.sha256(v.read_bytes()).hexdigest()
                                 for k, v in sources.items()})
    if manifest.exists():
        if _read(manifest) != spec:
            raise ValueError("Config or source changed. Use a fresh run name.")
    elif directory.exists() or any(p.name not in ("train.log", "pipeline.lock") for p in logs.iterdir()):
        raise FileExistsError("Run already exists")
    else:
        save_json(spec, manifest)
    status = logs / "progress.json"
    state = _read(status) if status.exists() else dict(rows=[], elapsed=0., pending={})
    rows = state["rows"]
    _csv(logs, rows)
    if (logs / "summary.json").exists():
        print("Skipping completed v4 pipeline")
        return _read(logs / "summary.json")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required by this preset")
    torch.set_num_threads(1)
    print(f"device={cfg['device']} workers={cfg['workers']} completed={len(rows)}", flush=True)
    tick = perf_counter()

    def commit() -> None:
        nonlocal tick
        now = perf_counter()
        state["elapsed"] += now - tick
        tick = now
        save_json(state, status)

    players = {k: export(path, logs / f"{k}.npz") for k, path in sources.items()}
    players["heuristic"] = Player()
    if not players["v3a"].search:
        players["v3a"] = Player(players["v3a"].weights, SearchConfig())
    opponents = tuple(players[k] for k in ("heuristic", "v2a", "v3a"))
    with worker_pool(cfg["workers"]) as pool:
        while state["pending"] or not stop(cfg, rows, state["elapsed"]):
            n = len(rows) + 1
            prev = next((r["generation"] for r in reversed(rows) if r["accepted"]), 0)
            champion = Player(logs / f"gen-{prev}.npz", serving) if prev else players["v3a"]
            source = logs / f"gen-{prev}.pt" if prev else sources["v3a"]
            path = logs / f"gen-{n}.pt"
            row = state["pending"]
            if not row:
                row.update(generation=n, champion=prev, start=state["elapsed"])
                commit()
            print(f"generation={n} champion={prev} elapsed={state['elapsed']:.1f}", flush=True)
            if "decisions" not in row:
                row.update(generate(pool, logs / f"play-{n}", _seed(cfg, TRAIN, n),
                                    champion, opponents, sampling, state["elapsed"] - row["start"], commit))
                commit()
                print(f"games/hour={row['games_hour']:.1f}", flush=True)
            if "policy_ce" not in row:
                shards = [p for j in range(max(1, n - cfg["window"] + 1), n + 1)
                          for p in sorted((logs / f"play-{j}").glob("*.npz"))]
                row.update(learn(source, path, shards, n, cfg["device"], serving, **cfg["training"]))
                commit()
                print(f"policy_ce={row['policy_ce']:.5f} value_mse={row['value_mse']:.5f}", flush=True)
            field = dict(candidate=export(path, path.with_suffix(".npz")), champion=champion)
            gate = match(pool, cfg["workers"], field, ["candidate"] + ["champion"] * 3,
                         cfg["gate_games"], _seed(cfg, GATE, n))
            row.update(**_candidate(gate), accepted=passed(gate), gate_seed=gate["seed"],
                       gate_seconds=gate["seconds"], seconds=state["elapsed"] + perf_counter() - tick - row["start"])
            rows.append(row)
            state["pending"] = {}
            commit()
            _csv(logs, rows)
            print(f"generation={n} accepted={row['accepted']}", flush=True)
        return _final(pool, cfg, logs, players, state, directory, serving)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v4.yaml"))
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        sys.stdout = sys.stderr = args.log.open("a", encoding="utf-8", buffering=1)
    start = perf_counter()
    pipeline(yaml.safe_load(args.config.read_text()), args.run)
    print(f"Pipeline complete in {perf_counter() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
