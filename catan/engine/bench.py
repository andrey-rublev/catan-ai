"""Single-threaded, uniform legal-action self-play benchmark."""
import argparse
from random import Random
from time import perf_counter

from .game import Game


def run(games: int, players: int, seed: int, individual_steps: bool = False) -> None:
    policy = Random(seed)
    draws = turns = steps = 0
    start = perf_counter()
    for i in range(games):
        game = Game.new(players, seed + i)
        if individual_steps:
            while not game.is_over:
                moves = game.legal_actions()
                game.step(moves[0] if len(moves) == 1 else policy.choice(moves))
                steps += 1
        else:
            steps += game.random_playout(policy)
        draws += game.winner is None
        turns += game.state.turn
    elapsed = perf_counter() - start
    print(f"{games} games, {players} players, {turns} turns, {steps} steps, {draws} draws")
    print(f"{elapsed:.3f} s, {games / elapsed:.1f} games/sec, {steps / elapsed:.0f} steps/sec")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--individual-steps", action="store_true",
                        help="Call legal_actions and step for every decision")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    run(args.games, args.players, args.seed, args.individual_steps)
