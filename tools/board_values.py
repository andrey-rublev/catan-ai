"""Does a network that knows the island's shape judge positions better than today's flat one? Offline only.

Today's value network reads the board as one flat list, so it has to learn every corner separately. More games stopped
winning (docs/more_values.md) and a bigger flat network learned the luck in the results (docs/hard_values.md). This one
passes messages between hexes, corners and edges with the same weights everywhere. Fixed before the first full fit:
  * Data: every game of tools/hard_values.py. One training seed in 12 only chooses, and runs/hard_values/check judges.
  * Arms: small (32 units, 3 rounds) and medium (64 units, 4 rounds), both from scratch, PASSES passes, a random board
    symmetry each time. Each also counts averaged with "flat" in log-odds. The choosing games pick the pass and the arm.
  * flat is runs/more_values/value.npz: the best flat network from exactly these games. It had 0.81 thousandths less
    squared error than Hard's own values (value-final.npz) and still won nothing.
  * GOES ON only if the chosen network has less error than flat, whole 95% interval by game, and leads Hard's own values
    by at least 1.6 thousandths, twice what won nothing. rl_v11's network led by 2.3 when it won.
  * It installs nothing. A network that goes on still needs compiled code, a speed check and its own match.

    .venv\\Scripts\\python.exe tools/board_values.py --threads 20
    .venv\\Scripts\\python.exe tools/board_values.py --limit 3000 --out runs/board_values_smoke
"""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np
import torch
from torch import Tensor, nn

import hard_values as hard
import value_gaps as gaps
import value_size as size
from catan.engine.board import EDGE_VERTICES, TILE_VERTICES
from catan.rl.encode import EDGES, GLOBALS, TILES, VERTICES
from catan.rl.rollout import predict_values
from catan.rl.train import save_json

OUT = ROOT / "runs" / "board_values"
FLAT = ROOT / "runs" / "more_values" / "value.npz"
HARD = ROOT / "runs" / "hard_values" / "value-final.npz"
ARMS = dict(small=dict(width=32, rounds=3), medium=dict(width=64, rounds=4))
BATCH, PASSES, LR, NEEDED = 1024, 5, 1e-3, 1.6
SAVE = 500  # Steps between saves, so that a stopped job loses little.


def _spread(pairs, rows: int, columns: int) -> Tensor:
    """A matrix that adds up the ``columns`` things touching each of the ``rows`` things."""
    out = torch.zeros(rows, columns)
    for row, column in pairs:
        out[row, column] = 1
    return out


class Round(nn.Module):
    """Every corner hears its hexes, edges and the table. Then hexes, edges and the table hear the corners."""

    def __init__(self, width: int):
        super().__init__()
        def step(inputs: int) -> nn.Sequential:
            last = nn.Linear(width, width)
            nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)
            return nn.Sequential(nn.LayerNorm(inputs * width), nn.Linear(inputs * width, width), nn.ReLU(), last)
        self.corner, self.hex, self.edge, self.table = step(4), step(2), step(2), step(6)

    def forward(self, t, v, e, g, near, levels):
        wide = g.unsqueeze(1)
        v = v + self.corner(torch.cat((v, near["vt"] @ t, near["ve"] @ e, wide.expand_as(v)), -1))
        t = t + self.hex(torch.cat((t, near["vt"].T @ v), -1))
        e = e + self.edge(torch.cat((e, near["ve"].T @ v), -1))
        # The table hears each player's own buildings separately, and all corners together.
        owned = (levels.transpose(1, 2) @ v).flatten(1)
        g = g + self.table(torch.cat((g, owned, v.mean(1)), -1))
        return t, v, e, g


class BoardNet(nn.Module):
    def __init__(self, width: int, rounds: int):
        super().__init__()
        self.t, self.v, self.e = (nn.Linear(n, width) for n in (TILES[1], VERTICES[1], EDGES[1]))
        self.g = nn.Sequential(nn.Linear(GLOBALS, 2 * width), nn.ReLU(), nn.Linear(2 * width, width))
        self.rounds = nn.ModuleList(Round(width) for _ in range(rounds))
        self.out = nn.Sequential(nn.LayerNorm(6 * width), nn.Linear(6 * width, 2 * width), nn.ReLU(), nn.Linear(2 * width, 1))
        nn.init.constant_(self.out[-1].bias, -1.1)
        self.register_buffer("vt", _spread(((v, t) for t, vs in enumerate(TILE_VERTICES) for v in vs), 54, 19))
        self.register_buffer("ve", _spread(((v, e) for e, vs in enumerate(EDGE_VERTICES) for v in vs), 54, 72))

    def forward(self, x: Tensor) -> Tensor:
        """The log-odds that the viewing seat wins."""
        t, v, e, g = x.split((TILES[0] * TILES[1], VERTICES[0] * VERTICES[1], EDGES[0] * EDGES[1], GLOBALS), -1)
        v = v.unflatten(-1, VERTICES)
        levels, near = v[..., :4] + 2 * v[..., 4:8], dict(vt=self.vt, ve=self.ve)
        t, v, e, g = self.t(t.unflatten(-1, TILES)), self.v(v), self.e(e.unflatten(-1, EDGES)), self.g(g)
        for part in self.rounds:
            t, v, e, g = part(t, v, e, g, near, levels)
        return self.out(torch.cat((g, (levels.transpose(1, 2) @ v).flatten(1), v.mean(1)), -1)).squeeze(-1)


@torch.no_grad()
def judge(model: BoardNet, obs: Tensor) -> np.ndarray:
    return torch.cat([model(x.float()).sigmoid() for x in obs.split(4096)]).numpy().astype(float)


def blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(hard.odds(a) + hard.odds(b)) / 2))


def fit(name: str, obs: Tensor, won: Tensor, held: dict, out: Path) -> BoardNet:
    """Train one arm and return its best pass by the choosing games. Goes on from its last save."""
    torch.manual_seed(11)
    model = BoardNet(**ARMS[name])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    each = len(obs) // BATCH
    steps = PASSES * each
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, total_steps=steps, pct_start=.05)
    columns, choosing = torch.from_numpy(gaps.symmetries()), torch.from_numpy(held["obs"])
    state, done, history, best = out / f"{name}.pt", 0, [], None
    if state.exists():
        saved = torch.load(state, weights_only=True)
        model.load_state_dict(saved["model"]), optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        done, history, best = saved["done"], saved["history"], saved["best"]
        print(name, "goes on from step", done, "of", steps, flush=True)
    began, first, order = monotonic(), done, None
    while done < steps:
        if order is None or done % each == 0:
            order = torch.randperm(len(obs), generator=torch.Generator().manual_seed(done // each))
        at = done % each * BATCH
        picked = order[at:at + BATCH]
        turn = torch.randint(len(columns), (BATCH,), generator=torch.Generator().manual_seed(1_000_003 * (done + 1)))
        x = obs[picked].float().gather(1, columns[turn])
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), won[picked])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step(), schedule.step()
        done += 1
        if done % each == 0:
            history.append(float(np.mean((judge(model, choosing) - held["won"]) ** 2)))
            print(name, "pass", done // each, "choosing error", round(1000 * history[-1], 2), flush=True)
            if history[-1] == min(history):
                best = {k: v.clone() for k, v in model.state_dict().items()}
        if done % SAVE == 0 or done % each == 0:
            part = state.with_suffix(".part")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                            done=done, history=history, best=best), part)
            os.replace(part, state)
            left = (monotonic() - began) / (done - first) * (steps - done) / 60
            print(name, f"step {done} of {steps}, about {left:.0f} min left", flush=True)
    model.load_state_dict(best)
    return model


def network(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def run(args: argparse.Namespace) -> dict:
    seeds = sorted(int(p.stem) for p in (hard.OUT / "games").glob("*.npz"))
    seeds = set(seeds[:args.limit] if args.limit else seeds)
    data = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING)
    held = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING == 0)
    check = size.load(hard.OUT / "check", lambda s: True)
    print(len(seeds), "games", len(data["won"]), "positions", len(held["won"]), "choosing", len(check["won"]), "check", flush=True)
    obs, won = torch.from_numpy(data["obs"]), torch.from_numpy(data["won"].astype(np.float32))
    old = {k: {name: np.concatenate([predict_values(network(path), x.astype(np.float32)).astype(float)
                                     for x in np.array_split(d["obs"], 1 + len(d["obs"]) // 20_000)])
               for name, path in (("flat", FLAT), ("hard", HARD))} for k, d in (("held", held), ("check", check))}
    answers = dict(held={}, check={})
    for name in args.arms:
        model = fit(name, obs, won, held, args.out)
        for k, d in (("held", held), ("check", check)):
            alone = judge(model, torch.from_numpy(d["obs"]))
            answers[k][name], answers[k][f"{name}+flat"] = alone, blend(alone, old[k]["flat"])
    chosen = min(answers["held"], key=lambda n: np.mean((answers["held"][n] - held["won"]) ** 2))
    leads = {name: dict(flat=hard.lead(check, value, old["check"]["flat"]), hard=hard.lead(check, value, old["check"]["hard"]))
             for name, value in answers["check"].items()}
    won_it = leads[chosen]["flat"]["ci95"][0] > 0 and leads[chosen]["hard"]["gain"] >= NEEDED
    return dict(games=len(seeds), train=len(won), chosen=chosen, leads=leads,
                flat_over_hard=hard.lead(check, old["check"]["flat"], old["check"]["hard"]), goes_on=bool(won_it and not args.limit))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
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
