"""Can a network of today's size and speed learn the better judgement of the board network? Offline only.

tools/board_values.py found a judge with 1.88 thousandths less squared error than Hard's own values: the medium board
network averaged with "flat" (v12's values). It is too slow to play: Hard judges up to 850 positions for a move (p95),
which takes that network about 230 ms on one core. This teaches its answers to a network of exactly today's shape. The
answers carry less luck than the results of the games, which is what a flat network learned too much of
(docs/hard_values.md). Fixed before the first fit:
  * Data: every game of tools/hard_values.py, with the judge's win chance in place of the result. One training seed in 12
    only chooses, and runs/hard_values/check judges. Both of those keep the real results.
  * Starts: v12's values at learning rates 2e-4 and 6e-4, 5 passes each, a random board symmetry on every pass. The
    choosing games pick the pass and the start.
  * GOES ON only if it has less error than v12's values on the held-out games, whole 95% interval by game, and leads them
    by at least 0.4 thousandths. v12's own lead over v11 was 0.81, worth 0.82 points of win chance.
  * It installs nothing. If it goes on, it gets one match: the settings of runs/settings-v11a with the new values against
    three with v12's, on fresh boards (tools/lesson_match.py).
  * Added on 2026-12-29 after both starts had passed (0.44 and 0.59) and before any match: the error was still falling on
    the last pass, so "long" takes 20 passes at 1e-3. The choosing games pick among all three. Still one match.

This is not the closed idea of docs/student.md, a smaller and faster copy of today's own network.

    .venv\\Scripts\\python.exe -u tools/value_lesson.py --threads 20
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np
import torch

import board_values as board
import hard_values as hard
import value_size as size
from catan.rl.rollout import predict_values
from catan.rl.train import save_json

OUT = ROOT / "runs" / "value_lesson"
JUDGE = "medium"
ARMS = dict(slow=(2e-4, 5), fast=(6e-4, 5), long=(1e-3, 20))  # learning rate, passes
NEEDED = .4


def flat(obs: np.ndarray) -> np.ndarray:
    """v12's win chances."""
    weights = board.network(board.FLAT)
    return np.concatenate([predict_values(weights, x.astype(np.float32)) for x in np.array_split(obs, 1 + len(obs) // 20_000)]).astype(float)


def judge(out: Path = board.OUT) -> board.BoardNet:
    model = board.BoardNet(**board.ARMS[JUDGE])
    model.load_state_dict(torch.load(out / f"{JUDGE}.pt", weights_only=True)["best"])
    return model


def lessons(model: board.BoardNet, obs: np.ndarray, path: Path) -> np.ndarray:
    """The judge's win chances for every training position. Saved, so that a stopped job need not ask again."""
    if path.exists() and len(saved := np.load(path)) == len(obs):
        return saved
    answers = board.blend(board.judge(model, torch.from_numpy(obs)), flat(obs)).astype(np.float32)
    part = path.with_suffix(".part.npy")
    np.save(part, answers)
    os.replace(part, path)
    return answers


def learner(weights: dict[str, np.ndarray]) -> size.PolicyValue:
    model = size.load_model(ROOT / "checkpoints" / size.BASE / "best.pt")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return model


def fit(name: str, obs: torch.Tensor, target: torch.Tensor, held: dict, out: Path) -> tuple[dict, list]:
    """Train one start, or read it back. The history begins with the error before the first pass."""
    path = out / f"{name}.npz"
    if not path.exists():
        lr, passes = ARMS[name]
        steps = passes * (len(obs) // size.BATCH)
        weights, history = size.fit(learner(board.network(board.FLAT)), obs, target, torch.arange(len(obs)), held, steps, lr, "cpu")
        part = out / f"{name}.part.npz"
        np.savez(part, history=np.array(history), **weights)
        os.replace(part, path)
    weights = board.network(path)
    history = weights.pop("history").tolist()
    print(name, "choosing error", [round(1000 * x, 2) for x in history], flush=True)
    return weights, history


def run(args: argparse.Namespace) -> dict:
    seeds = sorted(int(p.stem) for p in (hard.OUT / "games").glob("*.npz"))
    seeds = set(seeds[:args.limit] if args.limit else seeds)
    data = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING)
    held = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING == 0)
    check = size.load(hard.OUT / "check", lambda s: True)
    print(len(seeds), "games", len(data["won"]), "positions", len(held["won"]), "choosing", len(check["won"]), "check", flush=True)
    model = judge()
    target = lessons(model, data["obs"], args.out / "lessons.npy")
    print("the judge has answered", flush=True)
    obs = torch.from_numpy(data["obs"])
    fits = {name: fit(name, obs, torch.from_numpy(target), held, args.out) for name in ARMS}
    chosen = min(fits, key=lambda k: min(fits[k][1]))
    np.savez(args.out / "value.part.npz", **fits[chosen][0])
    os.replace(args.out / "value.part.npz", args.out / "value.npz")

    positions = torch.from_numpy(check["obs"])
    old, today = flat(check["obs"]), predict_values(board.network(board.HARD), check["obs"].astype(np.float32)).astype(float)
    teacher = board.blend(board.judge(model, positions), old)
    leads = {name: dict(v12=hard.lead(check, value, old), hard=hard.lead(check, value, today), judge=hard.lead(check, value, teacher))
             for name, value in {**{k: size.values(learner(w), positions, "cpu") for k, (w, _) in fits.items()}, "the judge itself": teacher}.items()}
    lead = leads[chosen]["v12"]
    return dict(games=len(seeds), train=len(target), chosen=chosen, passes={k: h for k, (_, h) in fits.items()}, leads=leads,
                goes_on=bool(lead["ci95"][0] > 0 and lead["gain"] >= NEEDED and not args.limit))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="use only this many training games. It never goes on")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=lambda x: Path(x).resolve(), default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    result = run(args)
    save_json(result, args.out / "result.json")
    print(json.dumps(result, indent=1), flush=True)
    return 0 if result["goes_on"] or args.limit else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
