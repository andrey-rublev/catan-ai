"""Two Experts against two of every rival we have, one rival after another. Rules: docs/two_vs_two.md. Resumes where it stopped.

Runs on the PC, only through its queue, from Downloads\\GitHub\\catan-bots\\teams, a copy of this repository's code next to the other bots.

    ..\\..\\catan-ai\\.venv\\Scripts\\python.exe -u tools\\rivals\\two_vs_two.py --workers 26
    ..\\..\\catan-ai\\.venv\\Scripts\\python.exe -u tools\\rivals\\two_vs_two.py --search --boards 10
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOTS = ROOT.parent
OWN = ("medium", "city", "road", "army", "port", "raider")


def stages(boards: int, workers: int, out: Path) -> list[tuple[str, list, Path, int]]:
    """Name, command, results file and the games it must hold."""
    java = next(BOTS.glob("java/*/bin/java.exe"))
    common = ["--level", "expert", "--out", out]
    rows = [(f"our {bot}", ["own_match.py", "--bot", bot, "--boards", boards, "--workers", workers, *common],
             out / f"2v2-expert-vs-{bot}.jsonl", 6 * boards) for bot in OWN]
    rows += [(f"Catanatron {bot}", ["catanatron_match.py", "--ours", 2, "--bot", bot, "--boards", boards, "--workers", workers, *common],
              out / f"2v2-expert-vs-{bot}.jsonl", 6 * boards) for bot in ("value", "ab2")]
    rows.append(("Charlesworth network", ["charlesworth_match.py", "--ours", 2, "--boards", boards, "--workers", min(workers, 14), *common],
                 out / "2v2-expert-vs-network.jsonl", 6 * boards))
    rows.append(("JSettlers SMART", ["jsettlers_match.py", "--ours", 2, "--trades", "--java", java, "--jar", BOTS / "dl/jsettlers-2.6.10-full.jar",
                                     "--classes", ROOT / "bridge", "--batch", 4, "--games", 6 * boards, "--workers", min(workers, 20), *common],
                 out / "2v2-expert-vs-smart-trades.jsonl", 6 * boards))
    return rows


def search_stage(boards: int, out: Path) -> list[tuple[str, list, Path, int]]:
    """Charlesworth's stronger player. One game at a time: each of its two seats keeps 8 processes of about 0.8 GB."""
    return [("Charlesworth search", ["charlesworth_match.py", "--ours", 2, "--bot", "search", "--thinking", 10, "--processes", 8, "--boards", boards,
                                     "--workers", 1, "--seed", 2_681_000_000, "--level", "expert", "--out", out],
             out / "2v2-expert-vs-search.jsonl", 6 * boards)]


def read(path: Path) -> list[list[bool]]:
    """Wins in groups that share a board, which are resampled together."""
    groups: dict = {}
    for i, line in enumerate(path.read_text().splitlines() if path.exists() else []):
        row = json.loads(line)
        groups.setdefault(row.get("seed", i), []).extend(row.get("wins", [row.get("won")]))
    return list(groups.values())


def result(path: Path) -> dict:
    groups = read(path)
    wins, games = np.array([sum(g) for g in groups]), np.array([len(g) for g in groups])
    ids = np.random.default_rng(1).integers(len(groups), size=(10_000, len(groups)))
    low, high = np.percentile(wins[ids].sum(1) / games[ids].sum(1), [2.5, 97.5])
    return dict(wins=int(wins.sum()), games=int(games.sum()), rate=float(wins.sum() / games.sum()), ci95=[float(low), float(high)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--boards", type=int, default=200)
    parser.add_argument("--search", action="store_true", help="only Charlesworth's search player")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/two_vs_two")
    parser.add_argument("--only", help="part of a stage's name")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(CATANATRON=str(next(BOTS.glob("catanatron/*")) / "catanatron"), CHARLESWORTH=str(next(BOTS.glob("charlesworth/*"))),
                            PYTHONUTF8="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    table, short = {}, []
    for name, command, path, games in search_stage(args.boards, args.out) if args.search else stages(args.boards, args.workers, args.out):
        if args.only and args.only not in name:
            continue
        light = command[0] in ("catanatron_match.py", "jsettlers_match.py")
        python = BOTS / "venv/Scripts/python.exe" if light else Path(sys.executable)
        for _ in range(3):  # a rival's server may stop early; its games are then played again
            if sum(map(len, read(path))) >= games:
                break
            print("==", name, flush=True)
            subprocess.run([str(python), "-u", *map(str, [HERE / command[0], *command[1:]])], env=env, cwd=ROOT)
        if read(path):
            table[name] = result(path)
            print(name, json.dumps(table[name]), flush=True)
        if sum(map(len, read(path))) < games:
            short.append(name)
    (args.out / f"summary{'-search' * args.search}.json").write_text(json.dumps(dict(results=table, unfinished=short), indent=1))
    print(json.dumps(dict(results=table, unfinished=short), indent=1))
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
