"""Seeded, seat-balanced evaluation of two to four policies."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from math import sqrt
from multiprocessing import Pool
from random import Random

from catan.engine import Game
from . import STYLES, Bot, HeuristicBot, RandomBot


@dataclass(frozen=True, slots=True)
class BotResult:
    name: str
    wins: int
    win_rate: float
    ci95: tuple[float, float]
    mean_vp: float
    games_by_seat: tuple[int, ...]
    wins_by_seat: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MatchResult:
    n_games: int
    draws: int
    mean_turns: float
    bots: tuple[BotResult, ...]
    wins_by_seat: tuple[int, ...]


def _wilson(wins: int, n: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval, including boundary samples."""
    z = 1.959963984540054
    center = wins + z * z / 2
    radius = z * sqrt(wins * (1 - wins / n) + z * z / 4)
    total = n + z * z
    return (0.0 if wins == 0 else (center - radius) / total,
            1.0 if wins == n else (center + radius) / total)


def _play(index: int, *, bots: tuple[Bot, ...], seed: int,
          player_trades: bool) -> tuple[int | None, int, tuple[int, ...]]:
    # Seeds depend on entry and game index, never on process scheduling.
    rng = Random(f"{seed}:{index}")
    n = len(bots)
    game = Game.new(n, seed=rng.getrandbits(128), player_trades=player_trades)
    players = []
    for bot in bots:
        policy_seed = rng.getrandbits(128)
        factory = getattr(bot, "for_game", None)
        players.append(factory(policy_seed) if factory is not None else bot)

    # Entry j occupies seat (j + index) % n.
    while not game.is_over:
        moves = game.legal_actions()
        player = players[(game.current_player - index) % n]
        game.step(player.act(game, moves))
    scores = tuple(game.state.victory_points(seat) for seat in range(n))
    return game.winner, game.state.turn, scores


def play_match(bots: Sequence[Bot], n_games: int, seed: int = 0, workers: int = 1,
               *, player_trades: bool = False) -> MatchResult:
    """Return one row per input entry. Draws count in every denominator.

    Use stateless bots or implement for_game(seed) to return a fresh policy.
    With multiple workers, policies also need to be pickleable.
    """
    n = len(bots)
    if not 2 <= n <= 4:
        raise ValueError("Expected 2 to 4 bots")
    if n_games < 1 or workers < 1:
        raise ValueError("Games and workers must be positive")

    play = partial(_play, bots=tuple(bots), seed=seed, player_trades=player_trades)
    if workers == 1:
        results = map(play, range(n_games))
    else:
        with Pool(min(workers, n_games)) as pool:
            results = pool.map(play, range(n_games))

    games = [[0] * n for _ in bots]
    wins = [[0] * n for _ in bots]
    vp = [0] * n
    seat_wins = [0] * n
    turns = 0
    for index, (winner, length, scores) in enumerate(results):
        turns += length
        if winner is not None:
            seat_wins[winner] += 1
        for seat, score in enumerate(scores):
            entry = (seat - index) % n
            vp[entry] += score
            games[entry][seat] += 1
            wins[entry][seat] += seat == winner

    rows = []
    for j, bot in enumerate(bots):
        count = sum(wins[j])
        rows.append(BotResult(bot.name, count, count / n_games, _wilson(count, n_games),
                              vp[j] / n_games, tuple(games[j]), tuple(wins[j])))
    return MatchResult(n_games, n_games - sum(seat_wins), turns / n_games,
                       tuple(rows), tuple(seat_wins))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bots", default="heuristic,random,random,random")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--player-trades", action="store_true")
    args = parser.parse_args()
    types = {"random": RandomBot, "heuristic": HeuristicBot, **STYLES,
             "disabled": partial(HeuristicBot, trades=False),
             "responder": partial(HeuristicBot, propose=False)}
    try:
        bots = [types[name.strip()]() for name in args.bots.split(",")]
    except KeyError as exc:
        parser.error(f"Unknown bot {exc.args[0]!r}. Choose from {', '.join(types)}.")
    try:
        result = play_match(bots, args.games, args.seed, args.workers, player_trades=args.player_trades)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{result.n_games} games, seed {args.seed}, {result.draws} draws, "
          f"{result.mean_turns:.2f} mean turns")
    print("Entry          Wins    Rate      95% Wilson CI    Mean VP   Seat wins/games")
    for j, row in enumerate(result.bots):
        low, high = row.ci95
        seats = "  ".join(f"{w}/{g}" for w, g in zip(row.wins_by_seat, row.games_by_seat))
        print(f"{j} {row.name:<11} {row.wins:5} {row.win_rate:7.2%}  "
              f"[{low:7.2%}, {high:7.2%}]   {row.mean_vp:6.2f}   {seats}")
    print("Wins by seat", *result.wins_by_seat)


if __name__ == "__main__":
    main()
