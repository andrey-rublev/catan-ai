"""How good are the offers each search picks, by the search's own goal? A slow judge (full network, 64 worlds) scores them.

Every arm sees the same decisions of games between four v11a-offers. A score is the expected gain in win chance of the offer, 0 for no offer.
It says how much of Expert's better search an arm keeps. It does not say how many games it wins.

    .venv\\Scripts\\python.exe tools/offer_judge.py --minutes 1.5
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import Game, Phase, actions as A
from catan.rl.offer_mixed import slow_offers
from catan.rl.offers import search_offers
from catan.rl.trading import room_moves
from tools.next69 import hard

SEEDS = 2_870_000_600_000
# Hard with other settings; "slow" is Expert's search with Hard's reply model.
ARMS = dict(
    slow=dict(slow=True),
    offers3=dict(limit=60, ranked=160, asked=16, tried=5, offer_worlds=6),
)


def arm(settings: dict):
    bot, settings = hard(), dict(settings)
    if settings.pop("slow", False):
        slow_offers(bot)
    if "reply_worlds" in settings:
        bot.negotiator.ask.worlds = settings.pop("reply_worlds")
    for key, value in settings.items():
        if not hasattr(bot.negotiator, key):
            raise ValueError(key)
        setattr(bot.negotiator, key, value)
    return bot


def work(n: int, seconds: float, share: float) -> list:
    began, rng = perf_counter(), Random(n)
    table, expert = [hard() for _ in range(4)], hard()
    search_offers(expert)
    arms = dict(hard=hard(), expert=expert, **{k: arm(v) for k, v in ARMS.items()})
    judge = expert.negotiator
    rows, seed = [], SEEDS + 1000 * n
    while perf_counter() - began < seconds:
        game, seed = Game.new(4, seed=seed, player_trades=True), seed + 1
        while not game.is_over and perf_counter() - began < seconds:
            moves, p, s = room_moves(game), game.current_player, game.state
            if len(moves) > 1 and s.phase == Phase.MAIN and s.pending_offer is None and moves[-1] >= A.OFFER and rng.random() < share:
                view, picks, times = s.public_view(p), {}, {}
                for k, bot in arms.items():
                    if replies := getattr(bot.negotiator, "replies", None):
                        replies.beliefs.hard.update(dict.fromkeys(range(4), .9))  # In a match they learn that these rivals are Hard.
                    start = perf_counter()
                    picks[k] = bot.negotiator.propose(view, moves, A.END_TURN)
                    times[k] = 1000 * (perf_counter() - start)
                offers = sorted({i for i in picks.values() if i >= A.OFFER})
                chances = judge.ask(view, offers) if offers else {}
                judge.likely = {i: {q: x for q, x in some.items() if x >= .025} for i, some in chances.items()}
                worth = {i: judge._option(view, i, 64)[1] if judge.likely[i] else 0. for i in offers}
                rows.append([(worth.get(picks[k], 0.), times[k], picks[k] >= A.OFFER) for k in arms])
            game.step(moves[0] if len(moves) == 1 else table[p].act(game, moves))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(work, args.first + n, 60 * args.minutes, .3) for n in range(args.workers)]
        x = np.array([row for job in jobs for row in job.result()], float)
    base = x[:, 1, 0].mean() - x[:, 0, 0].mean()
    print(len(x), "decisions")
    for i, name in enumerate(("hard", "expert", *ARMS)):
        gain = x[:, i, 0] - x[:, 0, 0]
        print(f"{name:12} worth {100 * x[:, i, 0].mean():.3f} points  over hard {100 * gain.mean():+.3f} +- {196 * gain.std() / len(x) ** .5:.3f}"
              f"  of Expert's lead {gain.mean() / base:.0%}  offers {x[:, i, 2].mean():.0%}  ms mean {x[:, i, 1].mean():.0f} p95 {np.percentile(x[:, i, 1], 95):.0f} (busy laptop)")


if __name__ == "__main__":
    main()
