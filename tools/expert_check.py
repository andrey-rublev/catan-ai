"""Is Expert stronger when it is built from the next Hard? Fixed before the first game:

  * Expert is built from Hard's file, so installing the next Hard (runs/settings-lesson) changes it too. "new" is Expert from
    that file, "today" is Expert from v11a-offers. Each plays every seat of the same fresh boards against three of the next Hard.
  * With player trades, 5,000 boards x 4 seats:
      - better: the 95% interval of new's lead over today's, boards resampled, lies above 0.
      - above_hard: new's own interval lies above 25%, what the next Hard would win in that seat. Otherwise the app's two
        strongest levels could be equally strong.
  * Without player trades, where Expert compares more whole turns instead, 2,000 boards x 4 seats:
      - no_harm: the interval of the lead does not lie below 0. All matches of the next Hard so far were played with trades.
  * It passes if all three hold. One look, at the end. A miss of above_hard alone goes to the user.

    .venv\\Scripts\\python.exe -u tools/expert_check.py --workers 26            resumes
    .venv\\Scripts\\python.exe -u tools/expert_check.py --smoke --workers 4
"""
import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import settings_screen as S  # sets one thread for each process before NumPy is loaded

import numpy as np

import hard_values as hard
import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.offers import search_offers
from catan.rl.portable import PortableBot
from catan.rl.rollout import Leaves
from catan.rl.trading import room_moves

TODAY, NEXT, OUT = S.HARD, S.ROOT / "runs/settings-lesson/hard.npz", S.ROOT / "runs/expert_check"
ARMS = dict(today=TODAY, new=NEXT)
PARTS = dict(trades=(2_881_000_000_000, 5000), plain=(2_882_000_000_000, 2000))
TURNS = dict(plan_limit=400, plan_keep=16, plan_worlds=16, plan_final=64)  # catan.server.policies.EXPERT


@lru_cache(None)
def compiled(path: Path) -> Leaves:
    return Leaves(PortableBot(path).model.values)


def expert(path: Path, trades: bool) -> PortableBot:
    """The app's Expert from this file, as Policy._deepen makes it."""
    bot = PortableBot(path, trades=trades)
    if trades:
        search_offers(bot.trader)
        search = bot.trader.negotiator
        search.values = search.ask.values = compiled(path)  # The same values as Expert's own, sooner.
    else:
        bot.planner.config = replace(bot.planner.config, **TURNS)
        bot.planner.leaves = bot.planner.ranker = None
    return bot


@lru_cache(None)
def seats(arm: str, trades: bool) -> tuple[PortableBot, list[PortableBot]]:
    return expert(ARMS[arm], trades), [PortableBot(NEXT, trades=trades) for _ in range(3)]


def play(arm: str, seed: int, seat: int, trades: bool) -> tuple[bool, float]:
    game, spent = Game.new(4, seed=seed, player_trades=trades), 0.
    ours, others = seats(arm, trades)
    bots = [*others[:seat], ours, *others[seat:]]
    while not game.is_over:
        moves, p, start = room_moves(game), game.current_player, perf_counter()
        move = moves[0] if len(moves) == 1 else bots[p].act(game, moves)
        spent += (perf_counter() - start) * (p == seat)
        game.step(move)
    return game.winner == seat, spent


def board(seed: int, trades: bool) -> dict:
    rows = {arm: [play(arm, seed, seat, trades) for seat in range(4)] for arm in ARMS}
    return dict(seed=seed, rows={k: [w for w, _ in v] for k, v in rows.items()}, seconds={k: sum(s for _, s in v) for k, v in rows.items()})


def match(first: int, boards: int, workers: int, path: Path, trades: bool) -> dict:
    rows = sorted(refit.spread(range(first, first + boards), workers, path, board, trades), key=lambda row: row["seed"])
    wins = np.array([[sum(row["rows"][arm]) for arm in ARMS] for row in rows]) / 4
    ids = np.random.default_rng(first).integers(boards, size=(10_000, boards))
    low_high = lambda x: np.percentile(np.concatenate([x[part].mean(1) for part in np.split(ids, 100)]), [2.5, 97.5]).tolist()
    lead = wins[:, 1] - wins[:, 0]
    return dict(games=4 * boards, wins=dict(zip(ARMS, (4 * wins).sum(0).astype(int).tolist())), rates=dict(zip(ARMS, wins.mean(0).tolist())),
                new95=low_high(wins[:, 1]), lead=float(lead.mean()), lead95=low_high(lead),
                seconds_a_game={arm: sum(row["seconds"][arm] for row in rows) / (4 * boards) for arm in ARMS})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    [seats(arm, trades) for arm in ARMS for trades in (True, False)]
    out = OUT.with_name("expert_check_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    found = {}
    for part, (first, boards) in PARTS.items():
        if args.smoke:
            first, boards = first + S.SMOKE, 4
        found[part] = hard.step(part, match, first, boards, args.workers, out / f"{part}.jsonl", part == "trades", out=out)
    checks = dict(better=found["trades"]["lead95"][0] > 0, above_hard=found["trades"]["new95"][0] > .25, no_harm=found["plain"]["lead95"][1] >= 0)
    (out / "result.json").write_text(json.dumps(found | checks | dict(passed=all(checks.values())), indent=1))
    print(checks, flush=True)
    return 0 if all(checks.values()) or args.smoke else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
