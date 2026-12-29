"""Which of Hard's settings win games? Every seat of every game draws its own. Rules: docs/settings_screen.md.

    .venv\\Scripts\\python.exe -u tools/settings_screen.py --workers 26            resumes
    .venv\\Scripts\\python.exe -u tools/settings_screen.py --smoke --workers 4     a few games on other boards
"""
import argparse
from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import hard_values as hard
import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.evaluate import wilson
from catan.rl.portable import PortableModel
from catan.rl.rollout import check_values
from catan.rl.trading import TradeBot, room_moves

HARD, OUT = ROOT / "checkpoints/v11a-offers/hard.npz", ROOT / "runs/settings_screen"
NETS = dict(v12=ROOT / "runs/more_values/value.npz", v13=ROOT / "runs/offer_values/value.npz")
SCREEN, CONFIRM, SMOKE = 2_873_000_000_000, 2_874_000_000_000, 900_000_000
BLOCK, BOARDS = 10, 6000  # games in a file of the screen; boards x 4 seats in the confirmation

# Three values each, today's in the middle.
SCALES = {
    "policy.margin": (.005, .012, .024), "policy.risk": (.25, .55, .9), "policy.partner": (.1, .35, .65),
    "policy.danger": (.05, .15, .3), "policy.deficit": (0., .004, .01), "policy.limit": (7, 8, 9),
    "offers.margin": (0., .003, .009),
    "search.prior": (.04, .08, .16), "search.temperature": (.6, 1., 1.6), "search.close_gap": (.025, .045, .08),
    "search.draft_weight": (0., .008, .02), "search.defense_vp": (7, 8, 9),
    "search.plan_errors": (.5, 1., 1.6), "search.plan_lead": (.003, .01, .02),
}
# Today's first.
CHOICES = {
    "width": ("offers2", "offers3"), "values": ("v11", "v12", "v13"), "search.rounds": (1, 2), "search.tile": (False, True),
}
WIDE = dict(limit=60, ranked=160, asked=16, tried=5, offer_worlds=6)
KNOBS = SCALES | CHOICES
TODAY = tuple(1 if name in SCALES else 0 for name in KNOBS)


@lru_cache(None)
def model() -> tuple:
    m = PortableModel(HARD)
    weights, values = m.networks()
    return m, weights, values


@lru_cache(None)
def network(name: str) -> dict:
    _, weights, values = model()
    if name == "v11":
        return values
    with np.load(NETS[name]) as data:
        loaded = dict(data)
    check_values(loaded, weights)
    return loaded


def build(levels: tuple[int, ...], values: dict | None = None) -> TradeBot:
    """Hard with these settings, and other values if given. ``TODAY`` is exactly today's Hard."""
    m, weights, _ = model()
    chosen = {name: KNOBS[name][level] for name, level in zip(KNOBS, levels, strict=True)}
    part = lambda word: {k.removeprefix(word): v for k, v in chosen.items() if k.startswith(word)}
    bot = TradeBot(weights, replace(m.search, **part("search.")), trade_search=m.trade_search, trade_settings=m.trade_settings,
                   values=values or network(chosen["values"]))
    offers = bot.negotiator
    # Only our own side: the model of how rivals answer keeps their real settings.
    offers.policy, offers.margin = replace(offers.policy, **part("policy.")), chosen["offers.margin"]
    if chosen["width"] == "offers3":
        for key, value in WIDE.items():
            setattr(offers, key, value)
    return bot


def play(bots: list[TradeBot], seed: int) -> int | None:
    game = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves))
    return game.winner


def draw(seed: int) -> np.ndarray:
    sizes = [len(v) for v in KNOBS.values()]
    return np.random.default_rng([seed, 73]).integers(sizes, size=(4, len(sizes)))


def collect(block: int, folder: Path) -> None:
    seeds = range(block * BLOCK, (block + 1) * BLOCK)
    first = SCREEN + (SMOKE if "smoke" in str(folder) else 0)
    levels = np.array([draw(first + i) for i in seeds], np.int8)
    winners = [play([build(tuple(map(int, row))) for row in table], first + i) for i, table in zip(seeds, levels)]
    path = folder / f"{block}.npz"
    with path.with_suffix(".part").open("wb") as file:
        np.savez_compressed(file, levels=levels, winner=np.array([-1 if w is None else w for w in winners], np.int8))
    path.with_suffix(".part").replace(path)


def columns(levels: np.ndarray) -> np.ndarray:
    """One column for each value that isn't today's."""
    return np.concatenate([levels[..., k, None] == [i for i in range(len(v)) if i != TODAY[k]] for k, v in enumerate(KNOBS.values())],
                          -1).astype(float)


def logit(x: np.ndarray, winner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(seat wins) is proportional to exp(x @ w), which leaves out what all four seats share. Weights and their covariance."""
    n, w = len(x), np.zeros(x.shape[-1])
    for _ in range(25):
        p = np.exp(x @ w)
        p /= p.sum(1, keepdims=True)
        mean = np.einsum("ns,nsk->nk", p, x)
        slope = (x[np.arange(n), winner] - mean).sum(0)
        curve = np.einsum("ns,nsk,nsl->kl", p, x, x, optimize=True) - mean.T @ mean
        move = np.linalg.solve(curve, slope)
        w += move
        if np.abs(move).max() < 1e-10:
            break
    return w, np.linalg.inv(curve)


def fit(folder: Path) -> dict:
    parts = []
    for path in sorted(folder.glob("*.npz"), key=lambda p: int(p.stem)):
        with np.load(path) as data:
            parts.append((data["levels"], data["winner"]))
    levels, winner = (np.concatenate(x) for x in zip(*parts))
    done = winner >= 0
    x = columns(levels[done])
    seats = np.broadcast_to(np.eye(4)[:, 1:], (len(x), 4, 3))
    w, cov = logit(np.concatenate((x, seats), -1), winner[done].astype(int))
    error, at, table, best = np.sqrt(np.diag(cov)), 0, {}, list(TODAY)
    for k, (name, values) in enumerate(KNOBS.items()):
        others = [i for i in range(len(values)) if i != TODAY[k]]
        lead = 0.
        table[name] = {}
        for i in others:
            # In points of win chance for one such seat among three others that keep today's value.
            table[name][str(values[i])] = [round(float(v), 3) for v in (18.75 * w[at], 18.75 * error[at], w[at] / error[at])]
            if w[at] > 2 * error[at] and w[at] > lead:
                lead, best[k] = w[at], i
            at += 1
    chosen = {name: KNOBS[name][b] for name, b, t in zip(KNOBS, best, TODAY) if b != t}
    return dict(games=int(len(winner)), draws=int((~done).sum()), points_error_ratio=table, levels=best, chosen=chosen,
                predicted_points=round(sum(table[n][str(c)][0] for n, c in chosen.items()), 3),
                seats=w[-3:].tolist(), goes_on=bool(chosen))


def confirm(seed: int, levels: tuple[int, ...]) -> dict:
    return dict(seed=seed, rows=[play([build(levels if p == seat else TODAY) for p in range(4)], seed) == seat for seat in range(4)])


def match(levels: list[int], first: int, boards: int, workers: int, out: Path) -> dict:
    rows = refit.spread(range(first, first + boards), workers, out / "confirm.jsonl", confirm, tuple(levels))
    wins = np.array([sum(row["rows"]) for row in rows]) / 4
    ids = np.random.default_rng(first).integers(boards, size=(10_000, boards))
    ci = np.percentile(np.concatenate([wins[part].mean(1) for part in np.split(ids, 100)]), [2.5, 97.5]).tolist()
    total = int(4 * wins.sum())
    return dict(games=4 * boards, wins=total, rate=total / (4 * boards), by_board=ci, wilson=list(wilson(total, 4 * boards)), passed=ci[0] > .25)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--hours", type=float, default=13.)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    [network(name) for name in KNOBS["values"]]
    out, shift = OUT.with_name("settings_screen_smoke") if args.smoke else OUT, SMOKE * args.smoke
    (out / "games").mkdir(parents=True, exist_ok=True)
    hard.gather(out / "games", 0, .01 if args.smoke else args.hours, args.workers, collect)
    screen = hard.step("screen", fit, out / "games", out=out)
    if not (screen["goes_on"] or args.smoke):
        return hard.UNLUCKY
    result = hard.step("confirm", match, screen["levels"], CONFIRM + shift, 4 if args.smoke else BOARDS, args.workers, out, out=out)
    return 0 if result["passed"] and not args.smoke else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
