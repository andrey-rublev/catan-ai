"""How much whole-turn search fits into Hard's 50 ms now that rollouts are compiled (catan/rl/native.py)?

A larger budget made v11a-turns stronger (docs/deep_turns.md), but in Python it was too slow for Hard.

Fixed before the first timing:
  * every budget plays the release gate's own timing games: 20 games, one pinned core, against HeuristicBots.
  * the largest budget whose p95 is at most 47 ms for trades and for builds goes to the release gate as the candidate.
    The gate measures again and allows 50. If only ``fast`` fits, the idea is closed.
  * strength is decided by the release gate alone, against three v11a-turns with the installed ``fast`` budget.

    .venv\\Scripts\\python.exe tools/quick_turns.py        # about 5 minutes; keep the computer otherwise idle
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan.rl import native
from catan.rl.portable import PortableBot
from catan.rl.search import TurnSearch
from catan.rl.v8_play import timing
from catan.server.policies import EXPERT
from unittest.mock import patch

OUT = ROOT / "runs" / "quick_turns"
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
SEED, GAMES, ROOM_MS = 2_602_000_000_000, 20, 47.
# Smallest first. All keep the installed plan_errors and plan_lead.
BUDGETS = {
    "fast": {},
    "wide": dict(plan_limit=250, plan_keep=10, plan_worlds=4, plan_final=20),
    "large": dict(plan_limit=400, plan_keep=10, plan_worlds=8, plan_final=32),
    "deep": dict(plan_limit=400, plan_keep=12, plan_worlds=12, plan_final=48),
    "huge": EXPERT,
}


def measure(name: str, compiled: bool) -> dict:
    bot = PortableBot(CHAMPION).trader
    bot.planner.config = TurnSearch(**(asdict(bot.planner.config) | BUDGETS[name]))
    if not compiled:
        native._LIB = None
    elif native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    with patch("catan.rl.v8_play.build", lambda player, point: bot):
        return timing(None, None, SEED, GAMES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--one", choices=[*BUDGETS, "python"], help="time one budget in this process and print it")
    one = parser.parse_args().one
    if one:
        print(json.dumps(measure("fast", False) if one == "python" else measure(one, True)))
        return
    rows = {}
    for name in ("python", *BUDGETS):  # One after another, each in a fresh process that pins itself.
        done = subprocess.run([sys.executable, __file__, "--one", name], check=True, capture_output=True, text=True)
        rows[name] = json.loads(done.stdout)
        print(name, {k: round(rows[name][k]["p95"], 1) for k in ("trade", "build")}, flush=True)
    fits = [n for n in BUDGETS if max(rows[n][k]["p95"] for k in ("trade", "build")) <= ROOM_MS]
    chosen = fits[-1] if fits else None
    config = PortableBot(CHAMPION).model.search
    names = json.loads((ROOT / "docs" / "turn_plans.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(dict(chosen=chosen, rows=rows), indent=1))
    if chosen not in (None, "fast"):
        settings = {k: getattr(config, k) for k in names} | BUDGETS[chosen]
        (OUT / "turns.json").write_text(json.dumps(settings) + "\n")
    print("Goes to the release gate:", chosen)


if __name__ == "__main__":
    main()
