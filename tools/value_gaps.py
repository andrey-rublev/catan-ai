"""Can a value network learn the differences between turns of one position, and does that win more games?

tools/value_refit.py fitted single positions and learned too little. Fixed before the first training game:
  * Data: Hard AI games. At each turn, up to 5 of the turns the search would keep are carried out in one shared
    hidden world and played on one round with the same dice. HeuristicBots then finish the game from each reached
    position 24 times, on hidden cards and dice drawn from the same seeds for every turn of the group.
  * Target: the present value moved 0.54 of the way to the playout average, as in the refit. The loss is the
    refit's own loss plus GAP x the squared error of the differences from the group's mean.
  * Board symmetry: the harbours map onto themselves under 6 rotations and reflections. A fit may see each
    position under a random one of them on every pass.
  * Games are split by seed: the last 200 are the test, the 150 before them choose among the fits.
  * Learning: the share of the true error in the differences that a network explains. The two halves of the
    playouts share nothing, so their product has no playout noise in its mean.
  * GATE: the chosen fit goes on only if it explains more than runs/value_refit/value.npz on the test games, with a
    95% interval, by game, above zero.
  * PRIMARY: real games. One seat with the new values and ``fast`` turn plans against three Hard AIs (v7a-turns),
    600 fresh boards x 4 seats. Worth more work if it wins at least 26.5%.

    .venv\\Scripts\\python.exe tools/value_gaps.py collect --games 1400
    .venv\\Scripts\\python.exe tools/value_gaps.py fit
    .venv\\Scripts\\python.exe tools/value_gaps.py judge --games 60
    .venv\\Scripts\\python.exe tools/value_gaps.py match --games 600
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game
from catan.engine.board import EDGE_VERTICES, HARBOR_EDGES, TILE_VERTICES, VERTEX_NEIGHBORS
from catan.rl.encode import EDGES, INPUT_SIZE, TILES, VERTICES, encode
from catan.rl.rollout import predict_values
from catan.rl.search import determinize
from catan.rl.trading import room_moves
from catan.rl.turn_plans import _reach, _shortlist, play
from turn_plan_match import BASE, build
from turn_plan_probe import FOREVER
from turn_teacher_probe import options, planner

OUT = ROOT / "runs" / "value_gaps"
SHARE, GROUP, PLAYOUTS = refit.SHARE, 5, 24
VALIDATION, TEST = 150, 200
SEEDS = dict(collect=2_480_000_000_000, judge=2_481_000_000_000, match=2_482_000_000_000)


def playouts(base, view, plans: list, rng: Random) -> tuple[list, list[int]]:
    """The view each plan reaches one round later in one world, and which of its playouts are won, as bits."""
    p, steals, rolls = view.player, Random(0), Random(0)
    world = determinize(view, rng)
    steal_state = world.state.rng.getstate()
    dice = rng.getrandbits(128)
    reached = []
    for plan in plans:
        sim = world.clone(share_rng=True)
        sim.state.rng = steals
        steals.setstate(steal_state)
        play(sim, plan)
        rolls.seed(dice)
        base._advance(sim, p, view.turn + 4, rolls)
        if not sim.is_over:  # A finished game needs no value.
            reached.append(sim.state.public_view(p))
    wins = [0] * len(reached)
    if len(reached) > 1:
        for k in range(PLAYOUTS):
            deal, dice = rng.getrandbits(128), rng.getrandbits(128)
            for i, at in enumerate(reached):
                end = determinize(at, Random(deal))
                base._advance(end, p, FOREVER, Random(dice))
                wins[i] |= (end.winner == p) << k
    return reached, wins


def collect(seed: int) -> None:
    path = OUT / "games" / f"{seed}.npz"
    if path.exists():
        return
    actor, base, config = build("hard"), planner("hard"), planner("fast").config
    actor.planner.cache.clear()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"value-gaps:{seed}")
    obs, wins, group, last = [], [], [], -1
    while not game.is_over:
        s = game.state
        if s.turn != last and options(game):
            last, view = s.turn, s.public_view(game.current_player)
            left = _shortlist(base, view, _reach(view, config.plan_limit), config.plan_keep)
            reached, won = playouts(base, view, rng.sample(left, min(GROUP, len(left))), rng)
            if len(reached) > 1:
                obs += [encode(at).flat().astype(np.float16) for at in reached]
                wins += won
                group += [last] * len(won)
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    x, part = np.array(obs), path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, obs=x, wins=np.array(wins, np.uint32), group=np.array(group, np.int32),
                            value=predict_values(base.weights, x.astype(np.float32)))
    part.replace(path)


def symmetries() -> np.ndarray:
    """Input columns to read for each symmetry of the board that keeps the harbours in place."""
    tiles, edges = ({frozenset(vs): i for i, vs in enumerate(table)} for table in (TILE_VERTICES, EDGE_VERTICES))
    harbours = {frozenset(EDGE_VERTICES[e]) for e in HARBOR_EDGES}
    a, b = EDGE_VERTICES[HARBOR_EDGES[0]]
    found = []
    # The images of two neighbouring harbour corners settle the whole map.
    for u, v in [x for e in HARBOR_EDGES for x in (EDGE_VERTICES[e], EDGE_VERTICES[e][::-1])]:
        found += [m for m in _maps({a: u, b: v}, tiles) if {frozenset(m[i] for i in h) for h in harbours} == harbours]
    rows, start = [], TILES[0] * TILES[1]
    for m in found:
        columns = np.arange(INPUT_SIZE)
        for table, index, (count, width), offset in (
                (TILE_VERTICES, tiles, TILES, 0), ([(i,) for i in range(54)], None, VERTICES, start),
                (EDGE_VERTICES, edges, EDGES, start + VERTICES[0] * VERTICES[1])):
            for i in range(count):
                image = m[i] if index is None else index[frozenset(m[x] for x in table[i])]
                columns[offset + image * width:offset + (image + 1) * width] = np.arange(width) + offset + i * width
        rows.append(columns)
    return np.array(rows)


def _maps(known: dict[int, int], tiles: dict) -> list[dict[int, int]]:
    """Every one-to-one map of the corners that extends ``known`` and keeps neighbours and hexes together."""
    if len(known) == 54:
        return [known] if all(frozenset(known[v] for v in vs) in tiles for vs in TILE_VERTICES) else []
    v = next(v for u in known for v in VERTEX_NEIGHBORS[u] if v not in known)
    out = []
    for image in range(54):
        if (image not in known.values() and len(VERTEX_NEIGHBORS[image]) == len(VERTEX_NEIGHBORS[v])
                and all(known[n] in VERTEX_NEIGHBORS[image] for n in VERTEX_NEIGHBORS[v] if n in known)):
            out += _maps({**known, v: image}, tiles)
    return out


def load(paths: list[Path]) -> dict[str, np.ndarray]:
    """Rows of several games. ``group`` numbers the positions, ``game`` the games."""
    parts, groups = [], 0
    for n, path in enumerate(paths):
        with np.load(path) as data:
            part = dict(data)
        if not len(part["wins"]):
            continue
        _, local = np.unique(part["group"], return_inverse=True)
        part["group"], part["game"] = local + groups, np.full(len(local), n)
        groups += local.max() + 1
        parts.append(part)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    bits = data["wins"][:, None] >> np.arange(PLAYOUTS, dtype=np.uint32) & 1
    data["halves"] = np.stack((bits[:, ::2].mean(1), bits[:, 1::2].mean(1)))
    return data


def spread_out(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Differences from the mean of the group."""
    return x - (np.bincount(group, x) / np.bincount(group))[group]


def errors(data: dict, value: np.ndarray, gaps: bool) -> np.ndarray:
    """Squared error against the playouts per game, without playout noise."""
    miss = [value.astype(float) - half for half in data["halves"]]
    if gaps:
        miss = [spread_out(x, data["group"]) for x in miss]
    return np.bincount(data["game"], miss[0] * miss[1])


def explained(data: dict, value: np.ndarray, gaps: bool = True) -> float:
    return float(1 - errors(data, value, gaps).sum() / errors(data, data["value"], gaps).sum())


def compare(data: dict, new: np.ndarray, old: np.ndarray) -> dict:
    """How much more of the error in the differences ``new`` explains than ``old``."""
    base, a, b = (errors(data, v, True) for v in (data["value"], new, old))
    rows = np.random.default_rng(0).integers(len(base), size=(4000, len(base)))
    boot = (b[rows].sum(1) - a[rows].sum(1)) / base[rows].sum(1)
    return dict(new=explained(data, new), old=explained(data, old), new_level=explained(data, new, False),
                old_level=explained(data, old, False), lead=float((b - a).sum() / base.sum()),
                ci95=np.percentile(boot, (2.5, 97.5)).tolist())


def train(data: dict, held: dict, gap: float, mirror: bool, extra: dict | None, epochs: int = 8, lr: float = 2e-4):
    """The pass that explains most of the differences on ``held``."""
    import torch
    from catan.rl.model import load_model
    rng = torch.Generator().manual_seed(11)  # Fits share one process, so each needs its own.
    model = load_model(ROOT / "checkpoints" / BASE / "best.pt")
    params = [p for name, p in model.named_parameters() if name.split(".")[0] not in ("policy", "site", "context")]
    mask = torch.ones(1, model.policy.out_features, dtype=torch.bool)
    columns = torch.from_numpy(symmetries())

    def tensors(d: dict, mean: np.ndarray) -> tuple:
        return torch.from_numpy(d["obs"]), torch.from_numpy((d["value"] + SHARE * (mean - d["value"])).astype(np.float32))

    obs, target = tensors(data, data["halves"].mean(0))
    more = tensors(extra, extra["wins"] / refit.PLAYOUTS) if extra else None
    starts = torch.from_numpy(np.flatnonzero(np.diff(data["group"], prepend=-1)))
    sizes = torch.diff(starts, append=torch.tensor([len(obs)]))

    def turn(x):
        x = x.float()
        return x.gather(1, columns[torch.randint(len(columns), (len(x),), generator=rng)]) if mirror else x

    @torch.no_grad()
    def predict(d: dict) -> np.ndarray:
        return torch.cat([model(o.float(), mask)[1] for o in torch.from_numpy(d["obs"]).split(4096)]).numpy()

    batches = len(starts) // 100
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batches)
    history, best, saved = [], -np.inf, None
    for _ in range(epochs):
        others = torch.randperm(len(more[0]), generator=rng).chunk(batches) if more else None
        for n, groups in enumerate(torch.randperm(len(starts), generator=rng).split(100)[:batches]):
            size = sizes[groups]
            label = torch.repeat_interleave(torch.arange(len(groups)), size)
            inside = torch.arange(len(label)) - torch.repeat_interleave(size.cumsum(0) - size, size)
            rows = starts[groups][label] + inside
            x, y = turn(obs[rows]), target[rows]
            if more:
                x, y = torch.cat((x, turn(more[0][others[n]]))), torch.cat((y, more[1][others[n]]))
            _, value = model(x, mask)
            loss = torch.nn.functional.binary_cross_entropy(value, y)
            miss = (value - y)[:len(rows)]
            mean = torch.zeros(len(groups)).index_add(0, label, miss) / size
            loss = loss + gap * (miss - mean[label]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        value = predict(held)
        history.append([round(explained(held, value, g), 4) for g in (True, False)])
        if history[-1][0] > best:
            best, saved = history[-1][0], model.cpu_weights()
    return best, saved, history


def fit() -> dict:
    files = sorted((OUT / "games").glob("*.npz"))
    data, held, test = load(files[:-TEST - VALIDATION]), load(files[-TEST - VALIDATION:-TEST]), load(files[-TEST:])
    parts = [dict(np.load(p)) for p in sorted((refit.OUT / "games").glob("*.npz"))]
    extra = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    import torch
    torch.set_num_threads(2)
    games, fits = data["game"].max() + 1, {}

    def attempt(name: str, rows: dict, *args) -> tuple:
        score, weights, history = train(rows, held, *args)
        fits[name] = dict(best=score, passes=history)
        print(name, json.dumps(fits[name]), flush=True)
        return score, name, weights, args

    def part(share: int) -> dict:
        keep = data["game"] < games // share
        return {k: v[:, keep] if k == "halves" else v[keep] for k, v in data.items()}

    with ThreadPoolExecutor(4) as pool:
        first = [pool.submit(attempt, f"gap {gap:g}, {'symmetry' if mirror else 'plain'}", data, gap, mirror, None)
                 for gap in (0., 10., 40.) for mirror in (False, True)]
        best = max((job.result() for job in first), key=lambda x: x[0])
        gap, mirror, _ = best[3]
        more = pool.submit(attempt, f"{best[1]}, refit data too", data, gap, mirror, extra)
        curve = [pool.submit(attempt, f"curve 1/{n}", part(n), gap, mirror, None) for n in (4, 2)]
        best = max(best, more.result(), key=lambda x: x[0])
        for job in curve:
            job.result()
    np.savez(OUT / "value.npz", **best[2])
    with np.load(refit.OUT / "value.npz") as old:
        old = predict_values(dict(old), test["obs"].astype(np.float32))
    # Not a rival for the gate: what today's network already gains by averaging its six answers.
    average = np.mean([predict_values(planner("hard").weights, test["obs"][:, c].astype(np.float32)) for c in symmetries()], 0)
    result = compare(test, predict_values(best[2], test["obs"].astype(np.float32)), old)
    return dict(train=len(data["wins"]), groups=int(data["group"].max() + 1), games=int(games), fits=fits, chosen=best[1],
                today_averaged=[explained(test, average), explained(test, average, False)], test=result, goes_on=result["ci95"][0] > 0)


def judge(seed: int, rate: float, count: int) -> dict:
    refit.OUT = OUT  # This worker process loads the new network, not the refit's.
    return refit.judge(seed, rate, count)


def match(seed: int) -> dict:
    refit.OUT = OUT
    return refit.match(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "fit", "judge", "match"))
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--rate", type=float, default=.25)
    parser.add_argument("--playouts", type=int, default=600)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    if args.step == "fit":
        result = fit()
    else:
        first = SEEDS[args.step]
        seeds = range(first, first + args.games)
        if args.step == "collect":
            refit.spread(seeds, args.workers, None, collect)
            return
        job = (judge, args.rate, args.playouts) if args.step == "judge" else (match,)
        result = refit.tally(args.step, refit.spread(seeds, args.workers, OUT / f"{args.step}.jsonl", *job))
    (OUT / f"{args.step}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
