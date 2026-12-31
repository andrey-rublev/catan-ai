"""Games between four of the best Hard AIs, for the next values to learn from. Collecting only: nothing is fitted here.

Every value network so far learned who wins when v7a-trader finishes the game (tools/hard_values.py). Hard has become much
stronger since, and a position is worth what strong players make of it. More games of the old kind stopped helping
(docs/more_values.md), so this changes who plays, not only how many games there are. Fixed before the first game:
  * Four equal players: the Hard of runs/settings-v11a with the values that won the last match. Those are the better
    teacher's (runs/board_teacher/value.npz) if tools/lesson_match.py --teacher passed, otherwise those of v12a-taught.
    The choice is written down once, at the start.
  * One row for each turn: what the player sees as the turn begins, which is where Hard's search asks for a value.
    Label: whether that player won this game. Rows of one game share its result, so intervals must go by game.
  * Seeds from 2,900,000,000,000. One seed in 12 will choose, and one in 12 will judge. Neither is trained on.

    .venv\\Scripts\\python.exe -u tools/strong_games.py --workers 26 --hours 16     resumes
    .venv\\Scripts\\python.exe -u tools/strong_games.py --workers 2 --hours 0 --out runs/strong_games_smoke
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import settings_screen as S  # sets one thread for each process before NumPy is loaded

import numpy as np

import hard_values as hard
import lesson_match as match
from catan.engine import Game, Phase
from catan.rl import native
from catan.rl.encode import INPUT_SIZE, encode
from catan.rl.trading import room_moves
from catan.rl.train import save_json, swap

OUT, FIRST = S.ROOT / "runs/strong_games", 2_900_000_000_000


def player(out: Path) -> Path:
    """The values that all four players use, chosen once."""
    note = out / "player.json"
    if not note.exists():
        result = match.TEACHER_OUT / "result.json"
        better = result.exists() and json.loads(result.read_text())["passed"]
        save_json(dict(values=(match.TEACHER if better else match.LESSON).relative_to(S.ROOT).as_posix()), note)
    return S.ROOT / json.loads(note.read_text())["values"]


@lru_cache(None)
def seats(values: Path) -> list:
    return [S.build(match.levels(), match.lesson(values)) for _ in range(4)]


def collect(seed: int, folder: Path) -> None:
    bots, game = seats(player(folder.parent)), Game.new(4, seed=seed, player_trades=True)
    rows, who, last = [], [], 0
    while not game.is_over:
        s, p = game.state, game.current_player
        if s.phase == Phase.PRE_ROLL and s.turn != last:
            last = s.turn
            rows.append(encode(s.public_view(p)).flat().astype(np.float16))
            who.append(p)
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else bots[p].act(game, moves))
    path = folder / f"{seed}.npz"
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, obs=np.array(rows, np.float16).reshape(-1, INPUT_SIZE), won=np.array(who) == game.winner)
    swap(part, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--hours", type=float, required=True, help="of work in all; 0 plays a few games")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Needs the compiled library")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print("values of the players:", player(out).relative_to(S.ROOT), flush=True)
    hard.gather(out / "games", FIRST, args.hours or 1e-6, args.workers, collect)
    print(sum(1 for _ in (out / "games").glob("*.npz")), "games", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
