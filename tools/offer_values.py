"""Does a value network taught by today's Hard AI's own games win more? This is the rl_v13 run.

v11a-offers still judges positions with values learned from v7a-trader's games, where each player made few trades. It trades far
more itself, so what a hand is worth may have changed. More games of the old kind won nothing (docs/more_values.md); these are
games of another kind. Fixed before the first fit:
  * Data: whole games between four v11a-offers with trades on. One turn in 10 starts with a random turn from the search's
    shortlist, so that worse positions occur too. The label is who won that game.
  * From each game 12 positions of the player whose main phase begins, and 4 seen by another player, because trades are judged
    from the partner's side as well.
  * Start: today's value network. 5 passes, a random board symmetry on every pass, and one block of games in 12 only chooses the
    pass. If it chooses no pass, today's network comes out unchanged and the run stops.
  * CHECK, after 5 hours and again after 18: less squared error than today's network on held-out games, on positions of the
    player to move, paired, whole 95% interval by game above zero. Otherwise the run stops.
  * PRIMARY: real games. v11a-offers with the new values against three v11a-offers, 1,200 fresh boards x 4 seats. Worth a release
    gate if it wins at least 26.5%. The new values also judge the ends of opening forecasts, as ``--values`` does in the gate.

    .venv\\Scripts\\python.exe tools/offer_values.py --workers 28             # resumes
    .venv\\Scripts\\python.exe tools/offer_values.py --smoke --workers 6      # never passes
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import hard_values as hard
import value_refit as refit
from catan.engine import Game, Phase
from catan.rl import native
from catan.rl.encode import INPUT_SIZE, encode
from catan.rl.league import Player
from catan.rl.portable import PortableModel
from catan.rl.release_gate import _CachedTrader
from catan.rl.rollout import check_values
from catan.rl.trading import TradeBot, room_moves
from catan.rl.turn_plans import MAX_ACTIONS, _best

OUT = ROOT / "runs" / "offer_values"
HARD = ROOT / "checkpoints" / "v11a-offers" / "hard.npz"
MATCH, CHECK, GAMES = 2_820_000_000_000, 2_821_000_000_000, 2_822_000_000_000
SMOKE = 1_000_000  # added to the seeds of a smoke run
BLOCK = 20  # games per file. A file is named after its number, and its games are seeded from it.
HELD = 200  # blocks that only the checks use
OWN, OTHERS, STRAY = 12, 4, .1
FIRST, LAST, BOARDS, BAR = 5., 18., 1200, .265
MOST = 3_200_000  # training positions that fit in the PC's memory


@lru_cache(None)
def player(seat: int) -> _CachedTrader:
    """One bot per seat, because each remembers how its rivals answered."""
    return _CachedTrader(Player(HARD, None))


def stray(bot: _CachedTrader, view, rng: Random) -> list[int]:
    """A random turn from those the search would compare."""
    listed = native.turns(view, bot.planner.config.plan_limit, MAX_ACTIONS)
    return list(rng.choice(_best(bot.planner, *listed, bot.planner.config.plan_keep))) if listed else []


def watch(seed: int) -> list[tuple[np.ndarray, bool, bool]]:
    """Play one game. For some of its positions: the inputs, whether the viewer won, and whether the viewer was to move."""
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"offer-values:{seed}")
    own, others, last, plan = [], [], -1, []
    while not game.is_over:
        s, p, moves = game.state, game.current_player, room_moves(game)
        if s.turn and s.turn != last and s.phase == Phase.MAIN and s.turn_player == p:
            last, view = s.turn, s.public_view(p)
            own.append((view, p))
            q = (p + rng.randrange(1, 4)) % 4
            others.append((s.public_view(q), q))
            if rng.random() < STRAY:
                plan = stray(player(p), view, rng)
        if plan and s.turn_player == p and plan[0] in moves:
            game.step(plan.pop(0))
            continue
        plan = []
        game.step(moves[0] if len(moves) == 1 else player(p).act(game, moves))
    return [(encode(view).flat().astype(np.float16), game.winner == q, mine) for some, count, mine in
            ((own, OWN, True), (others, OTHERS, False)) for view, q in rng.sample(some, min(count, len(some)))]


def collect(block: int, folder: Path, shift: int = 0) -> None:
    first = (CHECK if folder.name == "check" else GAMES) + shift + block * BLOCK
    rows = [(*row, seed) for seed in range(first, first + BLOCK) for row in watch(seed)]
    obs, won, mine, game = zip(*rows)
    path = folder / f"{block}.npz"
    with path.with_suffix(".part").open("wb") as file:
        np.savez_compressed(file, obs=np.array(obs), won=np.array(won, bool), mine=np.array(mine, bool), game=np.array(game))
    path.with_suffix(".part").replace(path)


def load(folder: Path, keep) -> dict[str, np.ndarray]:
    """Filled in place, because a second copy of the positions would not fit."""
    paths = [p for p in sorted(folder.glob("*.npz"), key=lambda p: int(p.stem)) if keep(int(p.stem))]
    parts, obs, n = [], np.empty((min(MOST, len(paths) * BLOCK * (OWN + OTHERS)), INPUT_SIZE), np.float16), 0
    for path in paths:
        with np.load(path) as data:
            size = len(data["won"])
            if n + size > len(obs):
                break
            obs[n:n + size] = data["obs"]
            parts.append({k: data[k] for k in ("won", "mine", "game")})
            n += size
    return dict({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, obs=obs[:n])


def fit(out: Path) -> dict:
    import torch
    import value_size as size

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load(out / "games", lambda b: b % hard.CHOOSING)
    held = load(out / "games", lambda b: b % hard.CHOOSING == 0)
    check = load(out / "check", lambda b: True)

    def model(weights: dict) -> size.PolicyValue:
        made = size.load_model(ROOT / "checkpoints" / size.BASE / "best.pt")
        made.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        return made.to(device)

    old = PortableModel(HARD).networks()[1]
    # The positions stay in memory, because they do not fit on the PC's graphics card.
    obs, won = torch.from_numpy(data["obs"]), torch.from_numpy(data["won"].astype(np.float32)).to(device)
    print(len(obs), "positions", device, flush=True)
    weights, history = size.fit(model(old), obs, won, torch.arange(len(obs), device=device), held,
                                size.PASSES * max(1, len(obs) // size.BATCH), 2e-4, device)
    with (out / "value.part").open("wb") as file:
        np.savez(file, **weights)
    (out / "value.part").replace(out / "value.npz")
    judged = torch.from_numpy(check["obs"])
    new, before = (size.values(model(w), judged, device) for w in (weights, old))
    lead = lambda rows: hard.lead(dict(won=check["won"][rows], game=check["game"][rows]), new[rows], before[rows])
    mine = lead(check["mine"])
    return dict(train=len(obs), games=len(np.unique(data["game"])), choosing=len(held["won"]), check=len(check["won"]),
                history=history, mine=mine, others=lead(~check["mine"]),
                sha256=sha256((out / "value.npz").read_bytes()).hexdigest(), goes_on=mine["ci95"][0] > 0)


@lru_cache(None)
def candidate(values: Path) -> _CachedTrader:
    """v11a-offers as the release gate would build it with ``--values``."""
    model, bot = PortableModel(HARD), _CachedTrader.__new__(_CachedTrader)
    weights, _ = model.networks()
    with np.load(values, allow_pickle=False) as data:
        new = check_values(dict(data), weights)
    TradeBot.__init__(bot, weights, model.search, trade_search=model.trade_search, trade_settings=model.trade_settings, values=new)
    bot.cache = {}
    return bot


def match(seed: int, values: Path) -> dict:
    wins = []
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves, p = room_moves(game), game.current_player
            game.step(moves[0] if len(moves) == 1 else (candidate(values) if p == seat else player(p)).act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def matches(out: Path, first: int, boards: int, workers: int) -> dict:
    result = refit.tally("match", refit.spread(range(first, first + boards), workers, out / "match.jsonl", match, out / "value.npz"))
    return result | dict(passed=boards == BOARDS and result["rate"] >= BAR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--smoke", action="store_true", help="a few games of other seeds, in runs/offer_values_smoke")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    out = OUT.with_name("offer_values_smoke") if args.smoke else OUT
    for folder in ("check", "games"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    missing = lambda folder, count: [b for b in range(count) if not (out / folder / f"{b}.npz").exists()]
    if args.smoke:
        for folder, count in (("check", 1), ("games", 3)):
            refit.spread(missing(folder, count), args.workers, None, collect, out / folder, SMOKE)
        print(json.dumps(fit(out), indent=1), json.dumps(matches(out, MATCH + SMOKE, 1, args.workers)))
        return hard.UNLUCKY
    refit.spread(missing("check", HELD), args.workers, None, collect, out / "check")
    for name, hours in (("first", FIRST), ("final", LAST)):
        hard.gather(out / "games", 0, hours, args.workers, collect)
        if not hard.step(name, fit, out, out=out)["goes_on"]:
            return hard.UNLUCKY
    return 0 if hard.step("match", matches, out, MATCH, BOARDS, args.workers, out=out)["passed"] else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
