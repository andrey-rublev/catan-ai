"""Would more games, longer training or a bigger network teach better values than rl_v11's recipe? Offline only.

Uses the games of tools/hard_values.py and changes nothing there. Fixed before the first fit:
  * Every arm starts from the HeuristicBot-taught network, as rl_v11's better start did, except "wide", which cannot.
  * quarter, half, all: that share of the training games, all with the same number of steps (5 passes of "all"), so only
    the data differs. If "all" still beats "half" clearly, more games are worth a PC run.
  * long: "all" with three times the steps. deep: "long" with 4 more blocks that start without effect. wide: "long" with
    1,024 units instead of 512, from scratch at a higher learning rate.
  * One training seed in 12 chooses the best pass of each arm. The held-out games (runs/hard_values/check) judge: less
    squared error than today's network, and than "all", in thousandths, paired, 95% by game.
  * This installs nothing and chooses no network. It only decides what the next training run should be. The held-out
    games have been used before, so a network picked here must still win its own match on fresh boards.

    .venv\\Scripts\\python.exe tools/value_size.py
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np
import torch

import hard_values as hard
import value_gaps as gaps
from catan.rl.encode import INPUT_SIZE
from catan.rl.model import PolicyValue, load_model
from catan.rl.train import save_json
from turn_plan_match import BASE

OUT = ROOT / "runs" / "value_size"
BATCH, PASSES = 512, 5
ARMS = dict(quarter=dict(share=4), half=dict(share=2), all={}, long=dict(times=3), deep=dict(times=3, blocks=4),
            wide=dict(times=3, hidden=1024, lr=1e-3))


def load(folder: Path, keep) -> dict[str, np.ndarray]:
    """hard_values.load, with threads and without a second copy of the positions: they take several gigabytes."""
    def labels(path: Path) -> dict:
        with np.load(path) as data:
            return dict(won=data["won"], value=data["value"], game=np.full(len(data["won"]), int(path.stem)))

    def positions(path: Path, first: int, last: int) -> None:
        with np.load(path) as data:
            obs[first:last] = data["obs"]

    paths = [p for p in sorted(folder.glob("*.npz")) if keep(int(p.stem))]
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(labels, paths))
        ends = np.cumsum([len(p["won"]) for p in parts])
        obs = np.empty((ends[-1], INPUT_SIZE), np.float16)
        list(pool.map(positions, paths, ends - [len(p["won"]) for p in parts], ends))
    return dict({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, obs=obs)


def start(blocks: int = 0, hidden: int = 0) -> PolicyValue:
    base = load_model(ROOT / "checkpoints" / BASE / "best.pt")
    if hidden:
        return PolicyValue(hidden, base.arch["blocks"])
    state = {k: torch.from_numpy(v) for k, v in hard.old_lesson().items()}
    model = PolicyValue(base.hidden, base.arch["blocks"] + blocks)
    fresh = model.state_dict()
    for i in range(base.arch["blocks"], base.arch["blocks"] + blocks):
        for part in ("weight", "bias"):
            fresh[f"blocks.{i}.3.{part}"].zero_()
    fresh.update(state)
    model.load_state_dict(fresh)
    return model


@torch.no_grad()
def values(model: PolicyValue, obs: torch.Tensor, device: str) -> np.ndarray:
    mask = torch.ones(1, model.policy.out_features, dtype=torch.bool, device=device)
    return torch.cat([model(x.to(device).float(), mask)[1] for x in obs.split(4096)]).cpu().numpy().astype(float)


def fit(model: PolicyValue, obs: torch.Tensor, won: torch.Tensor, rows: torch.Tensor, held: dict, steps: int, lr: float,
        device: str, teachers: Sequence[PolicyValue] = ()) -> tuple[dict, list]:
    """rl_v11's recipe (hard_values.train) with a set number of steps. Checks the choosing games PASSES times.

    ``obs`` may stay in memory when it does not fit on the graphics card. ``teachers`` replace the results of the games
    with the average of their own values for the same turned positions.
    """
    rng = torch.Generator(device).manual_seed(11)
    model.to(device)
    params = [p for key, p in model.named_parameters() if key.split(".")[0] not in ("policy", "site", "context")]
    mask = torch.ones(1, model.policy.out_features, dtype=torch.bool, device=device)
    columns = torch.from_numpy(gaps.symmetries()).to(device)
    choosing = torch.from_numpy(held["obs"])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    error = lambda: float(np.mean((values(model, choosing, device) - held["won"]) ** 2))
    history = [error()]
    best, saved = history[0], model.cpu_weights()
    order, at = rows[torch.randperm(len(rows), generator=rng, device=device)], 0
    for done in range(1, steps + 1):
        if at + BATCH > len(order):
            order, at = rows[torch.randperm(len(rows), generator=rng, device=device)], 0
        picked, at = order[at:at + BATCH], at + BATCH
        x = obs[picked.to(obs.device)].to(device).float()
        x = x.gather(1, columns[torch.randint(len(columns), (len(x),), generator=rng, device=device)])
        target = won[picked]
        if teachers:
            with torch.no_grad():
                target = torch.stack([teacher(x, mask)[1] for teacher in teachers]).mean(0)
        _, value = model(x, mask)
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.binary_cross_entropy(value, target).backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if done % (steps // PASSES) == 0:
            history.append(error())
            if history[-1] < best:
                best, saved = history[-1], model.cpu_weights()
    return saved, history


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--limit", type=int, default=0, help="use only this many training games, for a smoke test")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(p.stem) for p in (hard.OUT / "games").glob("*.npz"))
    if args.limit:
        seeds = seeds[:args.limit]
    seeds = set(seeds)
    data = load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING)
    held = load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING == 0)
    check = load(hard.OUT / "check", lambda s: True)
    result = dict(games=len(seeds), train=len(data["won"]), choosing=len(held["won"]), check=len(check["won"]), arms={})
    print(result, device, flush=True)
    games = torch.from_numpy(data["game"])
    obs = torch.from_numpy(data.pop("obs")).to(device)
    won = torch.from_numpy(data["won"].astype(np.float32)).to(device)
    checked, steps = torch.from_numpy(check["obs"]), PASSES * (len(obs) // BATCH)
    reached = {}
    for name in args.arms:
        arm, began = ARMS[name], monotonic()
        rows = torch.nonzero(games // hard.CHOOSING % arm.get("share", 1) == 0)[:, 0].to(device)
        torch.manual_seed(11)
        model = start(arm.get("blocks", 0), arm.get("hidden", 0))
        saved, history = fit(model, obs, won, rows, held, steps * arm.get("times", 1), arm.get("lr", 2e-4), device)
        np.savez(OUT / f"{name}.npz", **saved)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in saved.items()})
        reached[name] = values(model, checked, device)
        result["arms"][name] = dict(rows=len(rows), history=history, seconds=monotonic() - began,
                                    today=hard.lead(check, reached[name], check["value"]))
        if "all" in reached and name != "all":
            result["arms"][name]["all"] = hard.lead(check, reached[name], reached["all"])
        print(name, json.dumps(result["arms"][name]), flush=True)
        save_json(result, OUT / "result.json")
    for name in ("quarter", "half"):  # They run before "all".
        if name in reached and "all" in reached:
            result["arms"][name]["all"] = hard.lead(check, reached[name], reached["all"])
            print(name, "against all", result["arms"][name]["all"], flush=True)
    save_json(result, OUT / "result.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
