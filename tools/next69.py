"""Two privileged probes. Run with python -m tools.next69. No running scores."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy, deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import time
from typing import Callable

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from catan.engine import DevCard, Game, Phase, PublicView, actions as A
from catan.engine.game import _ROLLS
from catan.rl import native
from catan.rl.endgame import tactic
from catan.rl.evaluate import wilson
from catan.rl.portable import PortableModel
from catan.rl.train import swap
from catan.rl.trading import TradeBot, room_moves
from catan.rl.turn_plans import MAX_ACTIONS, MAX_PLANS, _reach, _shortlist

BASE = 2_860_000_000_000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/next69"
HARD = ROOT / "checkpoints/v11a-offers/hard.npz"
SHA = "b160a707f504449c91adc6af72edcf7b09900537f7b7b89dfa2b828a972bfed8"
Probe = Callable[[Game, TradeBot, list[int], int], int | None]


def building(move: int) -> bool:
    return A.ROAD <= move < A.DISCARD or A.TRADE <= move < A.ROBBER


def alternative(bot: TradeBot, view: PublicView) -> int:
    """Best ordinary plan without a card, with the empty plan as an option."""
    listed = native.turns(view, MAX_PLANS, MAX_ACTIONS)
    if listed is None:
        options = [(plan, sim) for plan, sim in _reach(view) if all(map(building, plan))]
        best = _shortlist(bot.planner, view, options, 1)[0]
    else:
        plans, leaves = listed
        keep = [i for i, plan in enumerate(plans) if all(map(building, plan))]
        best = plans[keep[int(bot.planner.leaves(leaves[keep]).argmax())]]
    return best[0] if best else A.END_TURN


def purchase(game: Game, bot: TradeBot, moves: list[int], usual: int) -> int | None:
    if A.BUY_DEV not in moves or not (building(usual) or usual in (A.END_TURN, A.BUY_DEV)):
        return None
    s, p = game.state, game.current_player
    view = s.public_view(p)
    if tactic(view, moves) is not None:
        return None
    card = s.dev_deck[-1]
    if card in (DevCard.VICTORY_POINT, DevCard.MONOPOLY):
        if not (A.CITY <= usual < A.DISCARD and view.my_vp < 7):
            return A.BUY_DEV
    if card == DevCard.KNIGHT and usual == A.BUY_DEV:
        ready = view.knights[p] + view.dev_cards[DevCard.KNIGHT]
        if view.largest_army == p or ready + 2 <= max(view.knights):
            return alternative(bot, view)
    return usual


def city(game: Game, bot: TradeBot, moves: list[int], usual: int) -> int | None:
    if not A.CITY <= usual < A.DISCARD:
        return None
    sites = [i for i in moves if A.CITY <= i < A.DISCARD]
    s = game.state
    if len(sites) < 2 or tactic(s.public_view(game.current_player), moves) is not None:
        return None
    rng = copy(s.rng)
    hits = [0] * 13
    after = 0
    for i in range(12):
        roll = rng.choice(_ROLLS)
        if roll == 7:
            after = 11 - i
            break
        hits[roll] += 1

    def score(move: int) -> tuple[int, bool]:
        total = 0
        for tile in s.board.vertex_tiles[move - A.CITY]:
            number = s.board.numbers[tile]
            if number:
                total += after * (6 - abs(7 - number))
                if tile != s.robber:
                    total += 36 * hits[number]
        return total, move == usual

    return max(sites, key=score)


@lru_cache(maxsize=2)
def model(path: Path = HARD) -> PortableModel:
    return PortableModel(path)


def hard(path: Path = HARD) -> TradeBot:
    m = model(path)
    bot = TradeBot(m.weights, m.search, trade_search=m.trade_search,
                   trade_settings=m.trade_settings, values=m.values)
    if not native.ready(bot.planner) or not hasattr(bot.negotiator, "observe"):
        raise RuntimeError("Needs the compiled library and a Hard that searches its offers")
    return bot


def fork(bot: TradeBot) -> TradeBot:
    """Retain independent mutable histories and share read-only inference arrays."""
    planner, search = bot.planner, bot.negotiator
    shared = (bot.weights, planner.weights, planner.main_policy, planner.opener,
              planner.leaves, search.weights, search.replies.values)
    return deepcopy(bot, {id(x): x for x in shared})


def decide(game: Game, bots: list[TradeBot], probe: Probe, active: set[int],
           counts: list[list[int]]) -> tuple[int, int]:
    p, moves = game.current_player, room_moves(game)
    if len(moves) == 1:
        return moves[0], moves[0]
    move = bots[p].act(game, moves)
    if (p in active and game.state.phase == Phase.MAIN
            and game.state.pending_offer is None and move < A.OFFER):
        legacy = [i for i in moves if i < A.ACTION_SPACE_SIZE]
        choice = probe(game, bots[p], legacy, move)
        if choice is not None:
            counts[p][0] += 1
            counts[p][1] += int(choice != move)
            return move, choice
    return move, move


def rotations(seed: int, probe: Probe, deadline: float) -> dict:
    """Until divergence, all four counterfactual tables have identical history."""
    game = Game.new(4, seed=seed, player_trades=True)
    bots = [hard() for _ in range(4)]
    active = set(range(4))
    counts = [[0, 0] for _ in range(4)]
    winners = [None] * 4
    while not game.is_over:
        if time() >= deadline:
            raise TimeoutError("Game budget spent")
        p = game.current_player
        move, choice = decide(game, bots, probe, active, counts)
        if move != choice and len(active) > 1:
            active.remove(p)
            other = game.clone()
            table = [fork(bot) for bot in bots]
            other.step(choice)
            focal = {p}
            while not other.is_over:
                if time() >= deadline:
                    raise TimeoutError("Game budget spent")
                other.step(decide(other, table, probe, focal, counts)[1])
            winners[p] = other.winner
            choice = move
        game.step(choice)
    for p in active:
        winners[p] = game.winner
    return dict(seed=seed, winners=winners, counts=counts)


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    swap(tmp, path)


def freeze(directory: Path, scripts: list[Path], rule: dict) -> str:
    files = [HARD, HARD.with_suffix(".json"), native.LIBRARY, native.SOURCE, *scripts]
    for sub in ("engine", "bots", "rl"):
        files.extend(p for p in (ROOT / "catan" / sub).rglob("*.py") if not p.name.startswith("next69"))
    files.extend((ROOT / "catan/rl").glob("offer_*.*"))
    meta = json.loads(HARD.with_suffix(".json").read_bytes())
    if meta["source_sha256"] != SHA or meta["trade_search"] != "offers2":
        raise RuntimeError("Unexpected Hard model")
    inputs = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}
    spec = dict(inputs=inputs, rule=rule, python=sys.version, numpy=np.__version__)
    lock = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    path = directory / "rule.json"
    if path.exists():
        if json.loads(path.read_bytes()) != spec:
            raise RuntimeError("Frozen inputs changed")
    else:
        save(path, spec)
    return lock


def record(directory: Path, seed: int, lock: str, probe: Probe, deadline: float) -> None:
    row = rotations(seed, probe, deadline)
    save(directory / f"{seed}.json", dict(lock=lock, **row))


def summarize(rows: list[dict], bootstrap: int, threshold: int) -> dict:
    wins = [sum(p == winner for p, winner in enumerate(row["winners"])) for row in rows]
    counts = np.array([row["counts"] for row in rows])
    totals = np.column_stack((wins, counts.sum(axis=1), (counts[:, :, 1] > 0).sum(axis=1)))
    games = len(rows) * 4
    rng = np.random.default_rng(bootstrap)
    ids = rng.choice(len(rows), (10000, len(rows)), replace=True)
    intervals = np.percentile(totals[ids].sum(axis=1) / games, [2.5, 97.5], axis=0)
    result = dict(games=games, passed=sum(wins) >= threshold, wilson=wilson(sum(wins), games))
    for name, total, ci in zip(("wins", "eligible", "changes", "affected"), totals.sum(0), intervals.T):
        result[name] = dict(total=int(total), rate=float(total / games), interval=ci.tolist())
    return result


def run(name: str, probe: Probe, seeds: range, threshold: int, bootstrap: int,
        lock: str, deadline: float) -> dict:
    directory = OUT / name
    directory.mkdir(exist_ok=True)
    summary = directory / "summary.json"
    if summary.exists():
        return json.loads(summary.read_bytes())
    missing = [seed for seed in seeds if not (directory / f"{seed}.json").exists()]
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(record, directory, seed, lock, probe, deadline) for seed in missing]
        try:
            for i, job in enumerate(as_completed(jobs), len(seeds) - len(missing) + 1):
                job.result()
                if i % 10 == 0 or i == 1:
                    print(name, i, "boards saved", flush=True)
        finally:
            for job in jobs:
                job.cancel()
    rows = []
    for seed in seeds:
        row = json.loads((directory / f"{seed}.json").read_bytes())
        if row["lock"] != lock or row["seed"] != seed or len(row["winners"]) != 4:
            raise RuntimeError(f"Invalid board {seed}")
        rows.append(row)
    result = dict(lock=lock, **summarize(rows, bootstrap, threshold))
    save(summary, result)
    return result


def budget() -> float:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "clock.json"
    if not path.exists():
        save(path, dict(start=time()))
    return json.loads(path.read_bytes())["start"] + 36000


def main() -> None:
    deadline = budget()
    rule = dict(base=BASE, offsets=[0, 10000], boards=300, threshold=348)
    lock = freeze(OUT, [Path(__file__).resolve()], rule)
    for i, probe in enumerate((purchase, city)):
        start = BASE + rule["offsets"][i]
        result = run(probe.__name__, probe, range(start, start + 300), 348,
                     BASE + 300000 + i, lock, deadline)
        print(probe.__name__, result, flush=True)


if __name__ == "__main__":
    main()
