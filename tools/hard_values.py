"""Can a value network learn from games finished by Hard AIs, and does it win more games? This is the rl_v11 run.

Values taught by HeuristicBot playouts won no games (docs/value_probe.md). Fixed before the first training game:
  * Data: Hard AI games. At each turn, one of the turns the search would keep is carried out and HeuristicBots play one
    round, as in the search. Four trading Hard AIs (v7a-trader, no turn plans) then finish the game once, on freshly
    dealt hidden cards. Turns of one position are not grouped: more boards teach more than more turns of the same one.
  * Label: that seat won or not, trusted fully. Loss: cross-entropy. Every pass turns each position at random by one of
    the board's six symmetries.
  * Two starts: today's network and runs/value_gaps/value.npz. One training seed in 12 only chooses the start and pass.
  * CHECK, after 6 hours: squared error on held-out games that nothing else uses, against today's network, paired, with
    a 95% interval by game. Today's network is first recalibrated (offset and slope of its log-odds) on the choosing
    games: removing an offset alone would not choose better turns. With few choosing games that correction is noise
    and makes today's network worse, so the new one must also beat today's as it is. The run stops unless both whole
    intervals are above zero and the error is also below that of runs/value_gaps/value.npz, which already lost its
    match and must not pass unchanged.
  * PRIMARY: collect up to 19 hours in all, fit again, then real games. One seat with the new values and ``fast`` turn
    plans against three Hard AIs (v7a-turns), 600 fresh boards x 4 seats. Worth a release gate if it wins at least 26.5%.

    .venv\\Scripts\\python.exe tools/hard_values.py collect --check --hours 2
    .venv\\Scripts\\python.exe tools/hard_values.py fit
    .venv\\Scripts\\python.exe tools/hard_values.py run --workers 28
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, wait
import json
from itertools import count
from pathlib import Path
from random import Random
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_gaps as gaps
import value_refit as refit
from catan.engine import Game
from catan.rl.encode import INPUT_SIZE, encode
from catan.rl.rollout import predict_values
from catan.rl.search import determinize
from catan.rl.trading import room_moves
from catan.rl.train import save_json, worker_pool
from catan.rl.turn_plans import _reach, _shortlist, play
from turn_plan_match import BASE, build
from turn_teacher_probe import options, planner
from value_probe import clustered

OUT = ROOT / "runs" / "hard_values"
SEEDS = dict(check=2_500_000_000_000, games=2_501_000_000_000, match=2_502_000_000_000)
FIRST, LAST, BAR = 6., 19., .265  # hours, hours, win rate
CHOOSING = 12
UNLUCKY = 3  # Exit code of a run that ended without a better network, so the launcher starts the next idea.


def finish(view, rng: Random) -> bool:
    """Whether the viewing seat wins one game finished by four trading Hard AIs."""
    bot, sim = build("hard"), determinize(view, rng)
    bot.planner.cache.clear()
    sim.state.player_trades = True
    while not sim.is_over:
        moves = room_moves(sim)
        sim.step(moves[0] if len(moves) == 1 else bot.act(sim, moves))
    return sim.winner == view.player


def collect(seed: int, folder: Path) -> None:
    actor, base, config = build("hard"), planner("hard"), planner("fast").config
    actor.planner.cache.clear()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"hard-values:{seed}")
    obs, won, last = [], [], -1
    while not game.is_over:
        s, p = game.state, game.current_player
        if s.turn != last and options(game):
            last, view = s.turn, s.public_view(p)
            sim = determinize(view, rng)
            play(sim, rng.choice(_shortlist(base, view, _reach(view, config.plan_limit), config.plan_keep)))
            base._advance(sim, p, view.turn + 4, Random(rng.getrandbits(128)))
            if not sim.is_over:  # A finished game needs no value.
                at = sim.state.public_view(p)
                obs.append(encode(at).flat().astype(np.float16))
                won.append(finish(at, rng))
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    x = np.array(obs, np.float16).reshape(-1, INPUT_SIZE)
    path = folder / f"{seed}.npz"
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, obs=x, won=np.array(won, bool), value=predict_values(base.weights, x.astype(np.float32)))
    part.replace(path)


def gather(folder: Path, first: int, hours: float, workers: int, collect=collect) -> None:
    """Collect games until ``folder`` has had ``hours`` of work in all, over any number of restarts."""
    folder.mkdir(parents=True, exist_ok=True)
    clock = folder / "clock.json"
    before = json.loads(clock.read_text())["hours"] if clock.exists() else 0.
    if before >= hours:
        return
    start, spent = monotonic(), lambda: before + (monotonic() - start) / 3600
    seeds = (s for s in count(first) if not (folder / f"{s}.npz").exists())
    with worker_pool(workers) as pool:
        jobs = {pool.submit(collect, next(seeds), folder) for _ in range(workers + 2)}
        while jobs:
            done, jobs = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                job.result()
                if spent() < hours:
                    jobs.add(pool.submit(collect, next(seeds), folder))
            save_json(dict(hours=spent()), clock)


def load(folder: Path, keep=lambda seed: True) -> dict[str, np.ndarray]:
    parts = []
    for path in sorted(folder.glob("*.npz")):
        if keep(int(path.stem)):
            with np.load(path) as data:
                parts.append(dict(data, game=np.full(len(data["won"]), int(path.stem))))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def odds(value: np.ndarray) -> np.ndarray:
    value = np.clip(value.astype(float), 1e-4, 1 - 1e-4)
    return np.log(value / (1 - value))


def calibration(value: np.ndarray, won: np.ndarray) -> np.ndarray:
    """Offset and slope for the log-odds of ``value`` that best predict ``won``."""
    x, w = np.stack((np.ones(len(value)), odds(value)), 1), np.array([0., 1.])
    for _ in range(25):
        p = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]), x.T @ (won - p))
    return w


def calibrated(value: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-w[0] - w[1] * odds(value)))


def lead(data: dict, new: np.ndarray, old: np.ndarray) -> dict:
    """How much smaller the squared error of ``new`` is, in thousandths. Luck in the result cancels on average."""
    won = data["won"].astype(float)
    gain, width = (1000 * x for x in clustered((old - won) ** 2 - (new - won) ** 2, data["game"]))
    return dict(gain=gain, ci95=[gain - width, gain + width], moved=float(100 * np.sqrt(np.mean((new - old) ** 2))))


def train(name: str, data: dict, held: dict, epochs: int, lr: float) -> tuple[float, dict, list]:
    """The pass with the least squared error on ``held``, starting from the network ``name``."""
    import torch
    from catan.rl.model import load_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = torch.Generator().manual_seed(11)
    model = load_model(ROOT / "checkpoints" / BASE / "best.pt")
    if name != "today":
        with np.load(gaps.OUT / "value.npz") as saved:
            model.load_state_dict({k: torch.from_numpy(v) for k, v in saved.items()})
    model.to(device)
    params = [p for key, p in model.named_parameters() if key.split(".")[0] not in ("policy", "site", "context")]
    mask = torch.ones(1, model.policy.out_features, dtype=torch.bool, device=device)
    columns = torch.from_numpy(gaps.symmetries()).to(device)
    obs, won = torch.from_numpy(data["obs"]), torch.from_numpy(data["won"].astype(np.float32))

    @torch.no_grad()
    def error() -> float:
        value = torch.cat([model(o.to(device).float(), mask)[1] for o in torch.from_numpy(held["obs"]).split(4096)])
        return float(np.mean((value.cpu().numpy() - held["won"]) ** 2))

    batches = max(1, len(obs) // 512)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batches)
    history = [error()]
    best, saved = history[0], model.cpu_weights()
    for _ in range(epochs):
        for rows in torch.randperm(len(obs), generator=rng).split(512)[:batches]:
            x = obs[rows].to(device).float()
            x = x.gather(1, columns[torch.randint(len(columns), (len(x),), generator=rng).to(device)])
            _, value = model(x, mask)
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy(value, won[rows].to(device)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        history.append(error())
        print(name, len(history) - 1, history[-1], flush=True)
        if history[-1] < best:
            best, saved = history[-1], model.cpu_weights()
    return best, saved, history


def learned(result: dict) -> bool:
    """The rule for going on after the first fit."""
    new = result["new"]
    beats_today = all(new[k]["ci95"][0] > 0 for k in ("primary", "plain"))
    return beats_today and new["primary"]["gain"] > result["heuristic_taught"]["primary"]["gain"]


def report(networks: dict[str, dict]) -> dict:
    """Each network against today's, recalibrated and as it is, on the held-out games."""
    held, choosing = load(OUT / "check"), load(OUT / "games", lambda s: s % CHOOSING == 0)
    w = calibration(choosing["value"], choosing["won"])
    fair = calibrated(held["value"], w)
    x = held["obs"].astype(np.float32)
    out = dict(positions=len(x), games=len(np.unique(held["game"])), wins=float(held["won"].mean()),
               today=float(held["value"].mean()), calibration=w.tolist())
    for name, weights in networks.items():
        new = predict_values(weights, x)
        out[name] = dict(primary=lead(held, new, fair), plain=lead(held, new, held["value"]))
    return out


def old_lesson() -> dict:
    with np.load(gaps.OUT / "value.npz") as data:
        return dict(data)


def fit(epochs: int, lr: float) -> dict:
    data = load(OUT / "games", lambda s: s % CHOOSING)
    held = load(OUT / "games", lambda s: s % CHOOSING == 0)
    fits = {name: train(name, data, held, epochs, lr) for name in ("today", "heuristic-taught")}
    name = min(fits, key=lambda k: fits[k][0])
    np.savez(OUT / "value.part.npz", **fits[name][1])
    (OUT / "value.part.npz").replace(OUT / "value.npz")
    result = report(dict(new=fits[name][1], heuristic_taught=old_lesson()))
    return dict(train=len(data["won"]), choosing=len(held["won"]), start=name,
                passes={k: v[2] for k, v in fits.items()}, **result, goes_on=learned(result))


def match(seed: int) -> dict:
    refit.OUT = OUT  # This worker process loads the new network, not the refit's.
    return refit.match(seed)


def matches(games: int, workers: int) -> dict:
    seeds = range(SEEDS["match"], SEEDS["match"] + games)
    return refit.tally("match", refit.spread(seeds, workers, OUT / "match.jsonl", match))


def step(name: str, job, *args, out: Path | None = None) -> dict:
    """``job(*args)``, or its saved result."""
    path = (out or OUT) / f"{name}.json"
    if not path.exists():
        save_json(job(*args), path)
        print(name, path.read_text(), flush=True)
    return json.loads(path.read_text())


def run(args) -> int:
    if not any((OUT / "check").glob("*.npz")):
        raise SystemExit("The held-out games are missing")
    gather(OUT / "games", SEEDS["games"], FIRST, args.workers)
    if not step("first", fit, args.epochs, args.lr)["goes_on"]:
        return UNLUCKY
    gather(OUT / "games", SEEDS["games"], LAST, args.workers)
    step("final", fit, args.epochs, args.lr)
    return 0 if step("match", matches, 600, args.workers)["rate"] >= BAR else UNLUCKY


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "report", "fit", "match", "run"))
    parser.add_argument("--check", action="store_true", help="collect held-out games")
    parser.add_argument("--seed", type=int, help="first training seed, so that two computers can share the work")
    parser.add_argument("--hours", type=float, default=1.)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "run":
        return run(args)
    if args.step == "collect":
        kind = "check" if args.check else "games"
        gather(OUT / kind, args.seed or SEEDS[kind], args.hours, args.workers)
        return 0
    result = dict(report=lambda: report(dict(heuristic_taught=old_lesson())), fit=lambda: fit(args.epochs, args.lr),
                  match=lambda: matches(args.games, args.workers))[args.step]()
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
