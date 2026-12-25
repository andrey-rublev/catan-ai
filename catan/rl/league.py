"""Four-seat matched evaluation. Workers load NumPy weights once per field."""
import argparse
import json
from collections import Counter
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from catan.bots import STYLES, HeuristicBot
from catan.engine import TRADE_ACTION_SPACE_SIZE, ActionType as K, Game, decode
from .encode import TO_ENGINE, decision
from .evaluate import wilson
from .rollout import predict
from .search import SearchBot, SearchConfig
from .train import worker_pool
from .trading import TradeBot, room_moves


@dataclass(frozen=True)
class Player:
    weights: Path | None = None
    search: SearchConfig | None = None
    style: str | None = None

    def __post_init__(self) -> None:
        if self.style is not None:
            if self.style not in STYLES:
                raise ValueError(f"Unknown style: {self.style}")
            if self.weights is not None or self.search is not None:
                raise ValueError("A bot style cannot also specify model weights or search")

    def build(self, *, player_trades: bool = False) -> HeuristicBot | SearchBot | TradeBot:
        if self.style is not None:
            return STYLES[self.style]()
        if self.weights is None:
            return HeuristicBot()
        with np.load(self.weights) as data:
            if any("/" in key for key in data.files):
                raise ValueError("A league player cannot have a separate value network")
            if player_trades or len(data["policy.bias"]) == TRADE_ACTION_SPACE_SIZE:
                return TradeBot(dict(data), self.search)
            return SearchBot(dict(data), self.search) if self.search else Greedy(dict(data))


class Greedy(SearchBot):
    def act(self, game: Game, legal_actions: list[int]) -> int:
        x, mask = decision(game)
        logits, _ = predict(self.weights, x[None], mask[None])
        return int(TO_ENGINE[game.current_player, logits.argmax()])


def export(checkpoint: Path, destination: Path, search: SearchConfig | None = None) -> Player:
    from .model import load_model

    model = load_model(checkpoint)
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **model.cpu_weights())
    destination.with_suffix(".tmp").replace(destination)
    return Player(destination, search or model.search)


@dataclass
class _Results:
    seats: Counter[str] = field(default_factory=Counter)
    wins: Counter[str] = field(default_factory=Counter)
    candidate_wins: Counter[str] = field(default_factory=Counter)
    actions: Counter[str] = field(default_factory=Counter)


def _record(actions: Counter[str], game: Game, move: int) -> None:
    kind, a, victim = decode(move)
    actions[kind.name] += 1
    s, p = game.state, game.current_player
    if kind == K.TRADE and s.trade_rates[p][a] < 4:
        actions["harbor_trades"] += 1
    if kind == K.MOVE_ROBBER and victim != -1:
        actions["thefts"] += 1
        leader = max(s.visible_vp(q) for q in range(s.num_players) if q != p)
        actions["leader_thefts"] += s.visible_vp(victim) == leader


def _lineup(field: list[str], board_seed: int) -> list[str]:
    """Use a separate, board-specific stream so worker count cannot change the draw."""
    return [field[0], *Random(f"styles:{board_seed}").sample(field[1:], 3)]


def _matches(entries: dict[str, Player], field: list[str], seed: int, indices: range,
             mixed: bool, profile: bool, player_trades: bool = False) -> _Results:
    bots = {player: player.build(player_trades=player_trades)
            for player in dict.fromkeys(entries.values())}
    results = _Results()
    for index in indices:
        board_seed = seed + index // 4
        names = _lineup(field, board_seed) if mixed else field
        seats = [bots[entries[name]] for name in names]
        results.seats.update(names)
        game = Game.new(seed=board_seed, player_trades=player_trades)
        while not game.is_over:
            moves = room_moves(game) if player_trades else game.legal_actions()
            entry = (game.current_player - index) % 4
            move = moves[0] if len(moves) == 1 else seats[entry].act(game, moves)
            if profile and entry == 0:
                _record(results.actions, game, move)
            game.step(move)
        if profile:
            results.actions["longest_road"] += game.state.longest_road == index % 4
            results.actions["largest_army"] += game.state.largest_army == index % 4
        if game.winner is not None:
            winner = (game.winner - index) % 4
            results.wins[names[winner]] += 1
            if mixed and winner == 0:
                results.candidate_wins.update(names[1:])
    return results


def _rate(wins: int, seats: int) -> dict:
    low, high = wilson(wins, seats)
    return dict(wins=wins, seats=seats, rate=wins / seats, low=low, high=high)


def match(pool: Executor, workers: int, players: dict[str, Player], field: list[str],
          games: int, seed: int, *, mixed: bool = False, profile: bool = False,
          player_trades: bool = False) -> dict:
    """In mixed mode, field[0] faces three distinct draws from field[1:] per board."""
    if workers < 1 or games < 4 or games % 4:
        raise ValueError("Expected positive workers and complete seat rotations")
    if mixed:
        if len(field) < 4 or len(set(field)) != len(field):
            raise ValueError("Expected a candidate and at least three distinct opponents")
    elif len(field) != 4:
        raise ValueError("Expected four entries")
    start = perf_counter()
    count = min(games, workers)
    entries = {k: players[k] for k in field}
    tasks = [pool.submit(_matches, entries, field, seed, range(i, games, count), mixed, profile,
                         player_trades)
             for i in range(count)]
    totals = _Results()
    for task in tasks:
        batch = task.result()
        totals.seats.update(batch.seats)
        totals.wins.update(batch.wins)
        totals.candidate_wins.update(batch.candidate_wins)
        totals.actions.update(batch.actions)
    table = {name: dict(**_rate(totals.wins[name], totals.seats[name]),
                        share=totals.wins[name] / games)
             for name in entries if totals.seats[name]}
    result = dict(field=field, seed=seed, games=games, draws=games - totals.wins.total(),
                  table=table, seconds=perf_counter() - start)
    if player_trades:
        result["player_trades"] = True
    if mixed:
        result["mixed"] = True
        result["candidate_against"] = {
            name: _rate(totals.candidate_wins[name], totals.seats[name])
            for name in field[1:] if totals.seats[name]
        }
    if profile:
        result["first_entry_counts"] = dict(totals.actions)
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", help="required for candidate")
    parser.add_argument("--field", default="candidate,v3a,v3a,v3a",
                        help="styles for three random opponents, or four comma-separated names "
                             f"(candidate, heuristic, v2a, v3a, {', '.join(STYLES)})")
    parser.add_argument("--profile", action="store_true", help="count first entry actions and awards")
    parser.add_argument("--player-trades", action="store_true")
    parser.add_argument("--tree", action="store_true", help="override candidate with original v4a tree")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4_200_000_000)
    args = parser.parse_args()
    mixed = args.field == "styles"
    field = ["candidate", *STYLES] if mixed else [s.strip() for s in args.field.split(",")]
    if not mixed and len(field) != 4:
        parser.error("--field expects styles or four comma-separated names")
    unknown = set(field).difference(STYLES, ("candidate", "heuristic", "v2a", "v3a"))
    if unknown:
        parser.error(f"Unknown players: {sorted(unknown)}")
    if "candidate" in field and not args.checkpoint:
        parser.error("candidate requires a checkpoint")
    if args.workers < 1 or args.games < 4 or args.games % 4:
        parser.error("use positive workers and a positive multiple of four games")
    search = None
    if args.tree:
        search = SearchConfig(worlds=4, simulations=6)
    with TemporaryDirectory() as folder, worker_pool(args.workers) as pool:
        dest = Path(folder)
        players = {name: Player(style=name) for name in STYLES}
        players["heuristic"] = Player()
        if "candidate" in field:
            players["candidate"] = export(args.checkpoint, dest / "candidate.npz", search)
        for name in ("v2a", "v3a"):
            if name in field:
                players[name] = export(Path("checkpoints") / name / "best.pt", dest / f"{name}.npz")
        match(pool, args.workers, players, field, args.games, args.seed,
              mixed=mixed, profile=args.profile, player_trades=args.player_trades)


if __name__ == "__main__":
    main()
