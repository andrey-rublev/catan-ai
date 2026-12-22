"""Mine and verify decisions from deterministic Hard self-play."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from itertools import repeat
import json
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game, Phase, PublicView, decode
from catan.engine.actions import ROLL
from .views import RESOURCES

if TYPE_CHECKING:
    from catan.rl.search import SearchBot

MARGIN = .04
PACK = Path(__file__).with_name("puzzles.json")
THEMES = {
    "opening": "Opening placement", "robber": "Robber & steal",
    "build": "Build or buy", "road": "Longest road",
    "trade": "Bank & ports", "endgame": "Endgame",
}
NAMES = ("Coral", "Blue", "Gold", "Violet")
PURCHASES = {"BUILD_CITY": "a city", "BUILD_SETTLEMENT": "a settlement",
             "BUY_DEV": "a development card", "BUILD_ROAD": "a road"}


def load_game(puzzle: dict) -> Game:
    state = puzzle["state"]
    game = Game.new(seed=state["seed"])
    for move in state["moves"]:
        game.step(move)
    return game


@lru_cache(maxsize=1)
def hard() -> "SearchBot":
    from catan.rl.portable import PORTABLE, SOURCE, PortableBot
    path = Path("checkpoints") / PORTABLE
    if path.exists():
        return PortableBot(path, trades=False).planner
    from catan.rl.search import SearchBot
    return SearchBot(SOURCE)


def chances(view: PublicView, legal: list[int]) -> dict[int, float]:
    """Expand the serving rollout to all actions. Exclude policy bonuses from probabilities."""
    from catan.rl.encode import encode
    from catan.rl.rollout import predict
    from catan.rl.search import determinize

    planner = hard()
    cfg = planner.config
    p = view.player
    rng = Random(cfg.seed + 100 * view.turn + view.setup_index * 4 + p)
    totals = np.zeros(len(legal))
    end = view.turn + 4 * cfg.rounds
    initial = (cfg.samples + 1) // 2
    budget = 2 * cfg.samples
    for start, stop in [(0, initial), (initial, budget)]:
        leaves, indices = [], []
        for _ in range(start, stop):
            world = determinize(view, rng)
            dice_seed = rng.getrandbits(128)
            for j, move in enumerate(legal):
                sim = world.clone()
                dice = Random(dice_seed)
                sim.step(move)
                while not sim.is_over:
                    s = sim.state
                    if s.turn >= end and s.turn_player == p and s.phase == Phase.MAIN:
                        break
                    action = planner.fast.act(sim, sim.legal_actions())
                    if action == ROLL:
                        s.rng, dice = dice, s.rng
                        sim.step(action)
                        s.rng, dice = dice, s.rng
                    else:
                        sim.step(action)
                if sim.is_over:
                    totals[j] += sim.winner == p
                else:
                    leaves.append(encode(sim.state.public_view(p)).flat())
                    indices.append(j)
        if leaves:
            _, values = predict(planner.weights, np.stack(leaves),
                                np.ones((len(leaves), ACTION_SPACE_SIZE), bool))
            np.add.at(totals, indices, values)
        ranked = sorted(totals / stop, reverse=True)
        if ranked[0] - ranked[1] < MARGIN:
            return {}
    return {i: round(float(n / budget), 5) for i, n in zip(legal, totals)}


def lesson(game: Game, v: PublicView, move: int, legal: list[int]) -> tuple[str, str] | None:
    kind, a, b = decode(move)
    k, p, board = kind.name, v.player, v.board
    if k not in PURCHASES and k not in ("TRADE", "MOVE_ROBBER", "PLAY_KNIGHT"):
        return None
    branch = game.clone()
    branch.step(move)
    after = branch.state.public_view(p)
    if branch.winner == p and k != "BUY_DEV":
        gain = {"BUILD_ROAD": "Claiming Longest Road", "PLAY_KNIGHT": "Taking Largest Army",
                "BUILD_CITY": "Upgrading to a city", "BUILD_SETTLEMENT": "Building a settlement"}[k]
        return "endgame", f"{gain} takes you from {v.my_vp} to {after.my_vp} VP and wins immediately."
    if k == "MOVE_ROBBER" and b >= 0 and board.resources[a] >= 0:
        sites = board.tile_vertices[a]
        if any(v.owners[x] == p for x in sites):
            return None
        lost = sum(v.buildings[x] for x in sites if v.owners[x] == b)
        return "robber", (f"Steal a card from {NAMES[b]} ({v.visible_vp[b]} visible VP). "
                          f"Each {board.numbers[a]} now denies them {lost} {RESOURCES[board.resources[a]]} "
                          "without blocking your production.")
    if k == "BUILD_ROAD" and after.road_lengths[p] > v.road_lengths[p]:
        length = after.road_lengths[p]
        if length < 3:
            return None
        rival = max(n for i, n in enumerate(v.road_lengths) if i != p)
        bonus = ("That earns Longest Road and 2 VP." if after.my_vp > v.my_vp else
                 f"The longest rival route has {rival} segments.")
        return "road", f"This extends your route from {v.road_lengths[p]} to {length} segments. {bonus}"
    options = {decode(i).kind.name for i in legal}
    if k == "TRADE":
        unlocked = {decode(i).kind.name for i in branch.legal_actions()} - options
        goal = next((name for key, name in PURCHASES.items() if key in unlocked), None)
        if goal:
            rate = v.trade_rates[p][a]
            return "trade", (f"The {rate} to 1 exchange turns {rate} {RESOURCES[a]} into the "
                             f"{RESOURCES[b]} you need for {goal} this turn.")
    if k in ("BUILD_CITY", "BUILD_SETTLEMENT"):
        opening = v.phase == Phase.SETUP_SETTLEMENT
        if not opening and len(options.intersection(PURCHASES)) < 2:
            return None
        tiles = [t for t in board.vertex_tiles[a] if board.numbers[t] and t != v.robber]
        if not tiles:
            return None
        income = ", ".join(f"{RESOURCES[board.resources[t]]} on {board.numbers[t]}" for t in tiles)
        pips = sum(6 - abs(7 - board.numbers[t]) for t in tiles)
        if opening:
            return "opening", (f"With {pips} pips, this site averages {pips} cards per 36 rolls "
                               f"while unblocked. It produces {income}.")
        effect = "The upgrade doubles" if k == "BUILD_CITY" else "Settling here adds"
        return "build", (f"{effect} production of {income} ({pips} active pips). "
                         f"You reach {after.my_vp} VP without relying on a card draw.")
    if (k == "BUY_DEV" and len(options.intersection(PURCHASES)) >= 2
            and v.largest_army != p and sum(v.knights) < 14):
        return "build", (f"Spend one sheep, wheat and ore for a chance at a point or a Knight. "
                         f"You have played {v.knights[p]} knights and need "
                         f"{max(3, max(v.knights)+1)-v.knights[p]} more to take Largest Army."
                         )
    return None


def analyze(game: Game, legal: list[int], pick: int, themes: set[str],
            medium: HeuristicBot) -> dict | None:
    view = game.state.public_view(game.current_player)
    # Screen roots using Hard's choice, but rank *every* legal branch on raw
    # win estimates. Robber tactics always get a comparison when requested.
    candidate = lesson(game, view, pick, legal)
    if not ((candidate and candidate[0] in themes) or
            (view.phase == Phase.ROBBER and "robber" in themes)):
        return None
    scores = chances(view, legal)
    if not scores:
        return None
    best, second = sorted(scores, key=scores.get, reverse=True)[:2]
    margin = round(scores[best] - scores[second], 5)
    result = lesson(game, view, best, legal)
    if not result or result[0] not in themes or margin <= MARGIN:
        return None
    theme, explanation = result
    hit = int(medium.choose(view, legal) == best)
    difficulty = round(100 * (1 - min(margin, .5)) - 25 * hit, 2)
    return dict(theme=theme, legal=legal, best=best, chances={str(k): n for k, n in scores.items()},
                samples=2 * hard().config.samples, margin=margin, medium_rate=hit,
                difficulty=difficulty, explanation=explanation)


def mine(seed: int, themes: set[str]) -> list[dict]:
    game = Game.new(seed=seed)
    moves, found = [], []
    seen = set()
    last_turn = -4
    medium = HeuristicBot()
    while not game.is_over:
        legal = game.legal_actions()
        pick = int(hard().act(game, legal))
        if len(legal) > 1 and game.state.turn >= last_turn + 4 and themes - seen:
            puzzle = analyze(game, legal, pick, themes - seen, medium)
            if puzzle:
                seen.add(puzzle["theme"])
                last_turn = game.state.turn
                found.append(dict(id=f"{seed}-{len(moves)}",
                                  state=dict(seed=seed, moves=moves.copy()), **puzzle))
        moves.append(pick)
        game.step(pick)
    return found


def build(games: int, seed: int, workers: int = 1, limit: int | None = None,
          extra_seeds: tuple[int, ...] = ()) -> list[dict]:
    seeds = list(dict.fromkeys([*range(seed, seed + games), *extra_seeds]))
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        run = pool.map if pool else map
        result = []
        counts = Counter()
        for offset in range(0, len(seeds), 12):
            active = {t for t in THEMES if not limit or counts[t] < limit}
            if not active:
                break
            for group in run(mine, seeds[offset:offset+12], repeat(active)):
                for item in group:
                    theme = item["theme"]
                    if not limit or counts[theme] < limit:
                        result.append(item)
                        counts[theme] += 1
        return curate(result)


def write_pack(path: Path, puzzles: list[dict]) -> None:
    path.write_text(json.dumps(puzzles, separators=(",", ":")) + "\n", encoding="utf-8")


def curate(puzzles: list[dict]) -> list[dict]:
    """Leave room for a third chart entry and require competing purchases."""
    alternatives = {"BUILD_CITY", "BUILD_SETTLEMENT", "BUY_DEV"}
    return [p for p in puzzles if len(p["legal"]) >= 3 and (
        p["theme"] != "build" or
        len(alternatives.intersection(decode(i).kind.name for i in p["legal"])) >= 2)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Maximum per theme")
    parser.add_argument("--extra-seeds", type=int, nargs="*", default=[],
                        help="Additional boards to mine after the contiguous seed range")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.games, args.workers) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Games, workers and limit must be positive")
    puzzles = build(args.games, args.seed, args.workers, args.limit, tuple(args.extra_seeds))
    write_pack(args.out, puzzles)
    print(Counter(x["theme"] for x in puzzles))


if __name__ == "__main__":
    main()
