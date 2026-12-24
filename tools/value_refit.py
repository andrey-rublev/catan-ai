"""Can a value network learn what the playouts in tools/value_probe.py know, and does it win more games?

Fixed before the first training game:
  * Data: Hard AI games. At each turn, several of the turns the search would keep are played out one round, and
    HeuristicBots finish the game from each reached position 24 times on freshly dealt hidden cards.
  * Target: the present value moved 0.54 of the way to the playout average. The probe measured that share of
    their disagreement to hold in games between Hard AIs.
  * The student is a separate copy of the network, used only for values. The policy stays exactly as it is.
  * Judge: fresh positions, whole turns, playouts by HeuristicBots to the end. Training used such playouts too, so
    this shows only whether the lesson was learned.
  * PRIMARY: real games. One seat with the new values and ``fast`` turn plans against three Hard AIs (v7a-turns),
    600 fresh boards x 4 seats. Worth a PC run if it wins at least 26.5%.

    .venv\\Scripts\\python.exe tools/value_refit.py collect --games 1000
    .venv\\Scripts\\python.exe tools/value_refit.py fit
    .venv\\Scripts\\python.exe tools/value_refit.py judge --games 60
    .venv\\Scripts\\python.exe tools/value_refit.py match --games 600
"""
import argparse
from concurrent.futures import as_completed
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import Game
from catan.rl.encode import encode
from catan.rl.evaluate import wilson
from catan.rl.portable import PortableModel
from catan.rl.rollout import predict_values
from catan.rl.search import SearchBot, determinize
from catan.rl.trading import TradeBot, room_moves
from catan.rl.train import worker_pool
from catan.rl.turn_plans import _reach, _shortlist, evaluate, play
from turn_plan_match import BASE, build
from turn_plan_probe import FOREVER, Turn
from turn_teacher_probe import options, planner
from value_probe import clustered

OUT = ROOT / "runs" / "value_refit"
SHARE, LEAVES, PLAYOUTS = .54, 5, 24
SEEDS = dict(collect=2_471_000_000_000, judge=2_472_000_000_000, match=2_473_000_000_000)


def collect(seed: int) -> int:
    path = OUT / "games" / f"{seed}.npz"
    if path.exists():
        return seed
    actor, base = build("hard"), planner("hard")
    config = planner("fast").config
    actor.planner.cache.clear()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"value-refit:{seed}")
    obs, wins, last = [], [], -1
    while not game.is_over:
        s, p = game.state, game.current_player
        if s.turn != last and options(game):
            last, view = s.turn, s.public_view(p)
            left = _shortlist(base, view, _reach(view, config.plan_limit), config.plan_keep)
            for _ in range(LEAVES):
                sim = determinize(view, rng)
                play(sim, rng.choice(left))
                base._advance(sim, p, view.turn + 4, Random(rng.getrandbits(128)))
                if sim.is_over:
                    continue
                at, won = sim.state.public_view(p), 0
                for _ in range(PLAYOUTS):
                    end = determinize(at, rng)
                    base._advance(end, p, FOREVER, Random(rng.getrandbits(128)))
                    won += end.winner == p
                obs.append(encode(at).flat().astype(np.float16))
                wins.append(won)
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    x = np.array(obs)
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, obs=x, wins=np.array(wins, np.uint8),
                            value=predict_values(base.weights, x.astype(np.float32)))
    part.replace(path)
    return seed


def fit(epochs: int, lr: float, out: Path, limit: int | None = None) -> dict:
    import torch
    from catan.rl.model import load_model
    torch.manual_seed(11)
    files = sorted((OUT / "games").glob("*.npz"))
    cut = len(files) - max(1, len(files) // 10)

    def read(paths: list[Path]) -> list:
        parts = [dict(np.load(p)) for p in paths]
        return [torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in ("obs", "wins", "value")]

    train, held = read(files[:cut][:limit]), read(files[cut:])
    model = load_model(ROOT / "checkpoints" / BASE / "best.pt")
    params = [p for name, p in model.named_parameters() if name.split(".")[0] not in ("policy", "site", "context")]
    mask = torch.ones(1, model.policy.out_features, dtype=torch.bool)

    @torch.no_grad()
    def check() -> dict:
        new = torch.cat([model(o.float(), mask)[1] for o in held[0].split(4096)])
        mean, old = held[1] / PLAYOUTS, held[2]
        noise = (mean * (1 - mean)).mean() / (PLAYOUTS - 1)
        before, after = ((v - mean).square().mean() - noise for v in (old, new))
        gap = mean - old
        return dict(error_before=float(before), error_after=float(after), explained=float(1 - after / before),
                    slope=float(((new - old) * gap).mean() / (new - old).square().mean().clamp(min=1e-9)))

    history, saved = [check()], model.cpu_weights()
    steps = epochs * (len(train[0]) // 512)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    target = train[2] + SHARE * (train[1] / PLAYOUTS - train[2])

    @torch.no_grad()
    def held_loss() -> float:
        new = torch.cat([model(o.float(), mask)[1] for o in held[0].split(4096)])
        return float((new - held[2] - SHARE * (held[1] / PLAYOUTS - held[2])).square().mean())

    history[0]["held"] = best = held_loss()
    for _ in range(epochs):
        for rows in torch.randperm(len(target)).split(512)[:len(target) // 512]:
            _, value = model(train[0][rows].float(), mask)
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy(value, target[rows]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        history.append(dict(check(), held=held_loss()))
        print(len(history) - 1, json.dumps(history[-1]), flush=True)
        if history[-1]["held"] < best:
            saved, best = model.cpu_weights(), history[-1]["held"]
    np.savez(out, **saved)
    return dict(train=len(target), held=len(held[0]), games=len(files[:cut][:limit]), before=history[0], after=min(history, key=lambda h: h["held"]))


@lru_cache(None)
def student() -> SearchBot:
    source = planner("fast")
    with np.load(OUT / "value.npz") as data:
        bot = SearchBot(dict(data), source.config)
    bot.main_policy = source.weights
    return bot


def judge(seed: int, rate: float, playouts: int) -> dict:
    actor, base = build("fast"), planner("hard")
    actor.planner.cache.clear()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"value-judge:{seed}")
    rows, last = [], -1
    while not game.is_over:
        s = game.state
        if s.turn != last and options(game):
            last = s.turn
            if rng.random() < rate:
                arms = [Turn(planner("fast")), Turn(student())]
                won = evaluate(base, s.public_view(game.current_player), arms, playouts, Random(rng.getrandbits(128)), FOREVER)
                rows.append(float((won[:, 1] - won[:, 0]).mean()))
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    return dict(seed=seed, rows=rows)


@lru_cache(None)
def trader() -> TradeBot:
    model = PortableModel(ROOT / "checkpoints" / BASE / "hard.npz")
    bot = TradeBot(model.cpu_weights(), student().config, trade_search=model.trade_search, trade_settings=model.trade_settings)
    # The negotiator holds the same planner, so it judges exchanges with the new values too.
    bot.planner.weights, bot.planner.main_policy = student().weights, student().main_policy
    return bot


def match(seed: int) -> dict:
    hard, bot, wins = build("fast"), trader(), []
    hard.planner.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            actor = bot if game.current_player == seat and game.state.turn else hard  # The opening is not under test.
            game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def spread(seeds: range, workers: int, path: Path | None, job, *args) -> list[dict]:
    """Run ``job(seed, *args)`` for every seed. Results are kept in ``path``, so an interrupted run resumes."""
    done = [json.loads(x) for x in path.read_text().splitlines()] if path and path.exists() else []
    seen = {g["seed"] for g in done}
    with worker_pool(workers) as pool:
        jobs = [pool.submit(job, s, *args) for s in seeds if s not in seen]
        for n, future in enumerate(as_completed(jobs), 1):
            row = future.result()
            if path:
                done.append(row)
                with path.open("a") as file:
                    file.write(json.dumps(row) + "\n")
            if n % 20 == 0:
                print(n, flush=True)
    return done


def tally(step: str, done: list[dict]) -> dict:
    values = [x for g in done for x in g["rows"]]
    mean, width = clustered(values, [g["seed"] for g in done for _ in g["rows"]])
    if step == "judge":
        return dict(positions=len(values), points_per_100_turns=round(1e4 * mean, 1), ci95=round(1e4 * width, 1))
    wins = int(sum(values))
    return dict(wins=wins, games=len(values), rate=mean, by_board=width, wilson=wilson(wins, len(values)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "fit", "judge", "match"))
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, help="first seed, when a step's usual seeds are spent")
    parser.add_argument("--rate", type=float, default=.25)
    parser.add_argument("--playouts", type=int, default=600)
    parser.add_argument("--limit", type=int, help="fit on this many games only, for a learning curve")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    if args.step == "fit":
        name = f"value-{args.limit}" if args.limit else "value"
        result = fit(args.epochs, args.lr, OUT / f"{name}.npz", args.limit)
        args.step = f"fit-{args.limit}" if args.limit else "fit"
    else:
        first = args.seed or SEEDS[args.step]
        job = {"collect": (collect,), "judge": (judge, args.rate, args.playouts), "match": (match,)}[args.step]
        path = None if args.step == "collect" else OUT / f"{args.step}.jsonl"
        done = spread(range(first, first + args.games), args.workers, path, *job)
        if args.step == "collect":
            return
        result = tally(args.step, done)
    (OUT / f"{args.step}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
