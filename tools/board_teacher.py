"""Does a better teacher make Hard's fast network judge better? On the graphics card. Offline only.

One board network (tools/board_values.py), averaged with v12's values, taught the values of the next Hard
(tools/value_lesson.py, 25.7% against three without them). That teacher was a single network of 64 units, trained once on
the processor. This trains more of them, averages them, and teaches again. Fixed before the first full fit:
  * Data, split and judge as before: one training seed in 12 only chooses, runs/hard_values/check judges.
  * New board networks from scratch: "twin" (the old medium one with another start), "long" (the same with 12 passes) and
    "big" (128 units, 6 rounds, 8 passes).
  * Teachers: each new network and all four together, averaged with v12's values in log-odds, half and half, and all four
    without v12's. The choosing games pick one.
  * The lesson is given only if that teacher has less error than the old one on the held-out games, whole 95% interval by
    game, and leads it by at least 0.4 thousandths.
  * Lessons: from the values of the next Hard (runs/value_lesson/value.npz) at 1e-3, 20 and 60 passes. The choosing games
    pick the pass and the lesson.
  * GOES ON only if the pupil leads the values of the next Hard by at least 0.4 thousandths, whole interval above zero.
  * It installs nothing. If it goes on, it gets one match of 40,000 games against three of the next Hard on fresh boards.
  * The held-out games have judged before, so only the match can show that the AI plays better.

    .venv\\Scripts\\python.exe -u tools/board_teacher.py
    .venv\\Scripts\\python.exe -u tools/board_teacher.py --limit 600 --passes 1 --out runs/board_teacher_smoke
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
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

import board_values as board
import hard_values as hard
import value_gaps as gaps
import value_lesson as lesson
from catan.rl.encode import INPUT_SIZE
from catan.rl.train import save_json

OUT = ROOT / "runs" / "board_teacher"
NETS = dict(twin=dict(width=64, rounds=4, passes=5, seed=12), long=dict(width=64, rounds=4, passes=12, seed=13),
            big=dict(width=128, rounds=6, passes=8, seed=14))
LESSONS = dict(short=20, full=60)  # passes
TEACHERS = {"twin+flat": (["twin"], True), "long+flat": (["long"], True), "big+flat": (["big"], True),
            "all+flat": (["medium", *NETS], True), "all": (["medium", *NETS], False)}
BATCH, LR, NEEDED = 1024, 1e-3, .4
SAVE_S = 120  # Seconds between saves, so that a stopped job loses little.


class Positions:
    """Positions with one byte for each number. Only about 200 different numbers occur in them.

    They are kept in ``store``, or on the device itself, and always handed out on the device.
    """

    def __init__(self, codes: Tensor, book: Tensor, device: str, store: str | None = None):
        self.codes, self.book = codes.to(store or device), book.to(device)

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, rows) -> Tensor:
        return self.book[self.codes[rows].to(self.book.device).int()]

    def split(self, n: int):
        return (self[i:i + n] for i in range(0, len(self), n))


def codebook(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """The 256 most frequent numbers of some games, and for every half-precision number the nearest of them."""
    seen, times = np.unique(np.concatenate([np.load(p)["obs"].astype(np.float16).ravel() for p in paths]), return_counts=True)
    book = np.sort(seen[np.argsort(-times, kind="stable")[:256]]).astype(np.float32)
    every = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    every = np.where(np.isfinite(every), every, 0)
    right = np.clip(np.searchsorted(book, every), 1, len(book) - 1) if len(book) > 1 else np.zeros(65536, int)
    left = np.maximum(right - 1, 0)
    return book, np.where(every - book[left] <= book[right] - every, left, right).astype(np.uint8)


def split(limit: int) -> dict[str, list[Path]]:
    """The training, choosing and held-out games of tools/hard_values.py."""
    games = sorted((hard.OUT / "games").glob("*.npz"), key=lambda p: int(p.stem))
    games = games[:limit] if limit else games
    return dict(train=[p for p in games if int(p.stem) % hard.CHOOSING], held=[p for p in games if int(p.stem) % hard.CHOOSING == 0],
                check=sorted((hard.OUT / "check").glob("*.npz")))


def pack(out: Path, groups: dict[str, list[Path]], most: int = 0) -> None:
    """Write the positions of each group in one byte per number. A finished file is kept.

    ``most`` limits the training positions of one game, picked at random: they share one result.
    """
    if (out / "book.npz").exists():
        with np.load(out / "book.npz") as data:
            book, nearest = data["book"], data["nearest"]
    else:
        book, nearest = codebook(groups["train"][::max(1, len(groups["train"]) // 1500)])
        np.savez(out / "book.part.npz", book=book, nearest=nearest)
        os.replace(out / "book.part.npz", out / "book.npz")

    for name, paths in groups.items():
        if (out / f"{name}.npz").exists():
            continue

        def picked(path: Path, n: int) -> np.ndarray:
            if name != "train" or not most or n <= most:
                return np.arange(n)
            return np.sort(np.random.default_rng(int(path.stem)).permutation(n)[:most])

        def results(path: Path) -> tuple[np.ndarray, np.ndarray]:
            with np.load(path) as data:
                won = data["won"]
            won = won[picked(path, len(won))]
            return won, np.full(len(won), int(path.stem))

        began = monotonic()
        with ThreadPoolExecutor(4) as pool:
            parts = list(pool.map(results, paths))
            ends = np.cumsum([len(won) for won, _ in parts])
            codes = np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.uint8, (int(ends[-1]), INPUT_SIZE))

            def positions(path: Path, last: int) -> float:
                with np.load(path) as data:
                    obs = data["obs"].astype(np.float16)
                obs = obs[picked(path, len(obs))]
                code = nearest[obs.view(np.uint16)]
                codes[last - len(obs):last] = code
                return float(np.abs(book[code] - obs).max())

            off = max(pool.map(positions, paths, ends))
        codes.flush()
        del codes
        np.savez(out / f"{name}.part.npz", won=np.concatenate([w for w, _ in parts]), game=np.concatenate([g for _, g in parts]))
        os.replace(out / f"{name}.part.npz", out / f"{name}.npz")
        print(f"packed {name}: {ends[-1]} positions, largest rounding {off:.4f}, {monotonic() - began:.0f} s", flush=True)


def unpack(out: Path, name: str, device: str, store: str | None = None) -> dict:
    with np.load(out / "book.npz") as data:
        book = torch.from_numpy(data["book"])
    source = np.load(out / f"{name}.npy", mmap_mode="r")
    codes = torch.empty(source.shape, dtype=torch.uint8, device=store or device)
    for i in range(0, len(source), 100_000):
        codes[i:i + 100_000] = torch.from_numpy(np.array(source[i:i + 100_000])).to(codes.device)
    with np.load(out / f"{name}.npz") as data:
        return dict(obs=Positions(codes, book, device, store), won=data["won"], game=data["game"])


@torch.no_grad()
def odds(model: nn.Module, obs: Positions) -> np.ndarray:
    return torch.cat([model(x) for x in obs.split(8192)]).float().cpu().numpy().astype(float)


def chance(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


class Flat(nn.Module):
    """A network of today's shape that answers in log-odds, as the board networks do."""

    def __init__(self, weights: dict[str, np.ndarray]):
        super().__init__()
        self.net = lesson.learner(weights)
        for key, p in self.net.named_parameters():
            p.requires_grad = key.split(".")[0] not in ("policy", "site", "context")

    def forward(self, x: Tensor) -> Tensor:
        mask = torch.ones(1, self.net.policy.out_features, dtype=torch.bool, device=x.device)
        return torch.logit(self.net(x, mask)[1], 1e-6)


def fit(name: str, model: nn.Module, obs: Positions, target: Tensor, held: dict, passes: int, seed: int, out: Path, decay: str,
        lr: float = LR) -> nn.Module:
    """Train and return the best pass by the choosing games. Goes on from its last save, with the same steps."""
    device = obs.codes.device
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    each = len(obs) // BATCH
    steps = passes * each
    schedule = (torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=.05) if decay == "cycle"
                else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps))
    columns = torch.from_numpy(gaps.symmetries()).to(device)
    state, done, history, best = out / f"{name}.pt", 0, [], None
    if state.exists():
        saved = torch.load(state, weights_only=True, map_location=device)
        model.load_state_dict(saved["model"]), optimizer.load_state_dict(saved["optimizer"]), schedule.load_state_dict(saved["schedule"])
        done, history, best = saved["done"], saved["history"], saved["best"]
        print(name, "goes on from step", done, "of", steps, flush=True)
    began, saved_at, first, order = monotonic(), monotonic(), done, None
    while done < steps:
        if order is None or done % each == 0:
            order = torch.randperm(len(obs), generator=torch.Generator().manual_seed(100 * seed + done // each)).to(device)
        picked = order[done % each * BATCH:][:BATCH]
        turn = torch.randint(len(columns), (BATCH,), generator=torch.Generator().manual_seed(1_000_003 * (done + 1) + seed)).to(device)
        x = obs[picked].gather(1, columns[turn])
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), target[picked])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step(), schedule.step()
        done += 1
        if done % each == 0:
            history.append(float(np.mean((chance(odds(model, held["obs"])) - held["won"]) ** 2)))
            print(name, "pass", done // each, "of", passes, "choosing error", round(1000 * history[-1], 2), flush=True)
            if history[-1] == min(history):
                best = {k: v.clone() for k, v in model.state_dict().items()}
        if done == steps or monotonic() - saved_at > SAVE_S or done - first == 200:
            part = state.with_suffix(".part")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                            done=done, history=history, best=best), part)
            os.replace(part, state)
            saved_at = monotonic()
            print(name, f"step {done} of {steps}, about {(saved_at - began) / (done - first) * (steps - done) / 60:.0f} min left", flush=True)
    model.load_state_dict(best)
    return model.eval()


def average(parts: dict[str, np.ndarray], names: list[str], flat: bool) -> np.ndarray:
    """A teacher's log-odds: its board networks count the same, and v12's values, if any, as much as all of them."""
    nets = np.mean([parts[n] for n in names], 0)
    return (nets + parts["flat"]) / 2 if flat else nets


def error(value: np.ndarray, data: dict) -> float:
    return float(np.mean((chance(value) - data["won"]) ** 2))


def run(args: argparse.Namespace) -> dict:
    pack(args.out, split(args.limit))
    train, held, check = (unpack(args.out, name, args.device) for name in ("train", "held", "check"))
    print(len(train["won"]), "positions", len(held["won"]), "choosing", len(check["won"]), "check", flush=True)
    won = torch.from_numpy(train["won"].astype(np.float32)).to(args.device)
    models = dict(flat=Flat(board.network(board.FLAT)), medium=lesson.judge())
    for name, arm in NETS.items():
        torch.manual_seed(arm["seed"])
        models[name] = fit(name, board.BoardNet(arm["width"], arm["rounds"]), train["obs"], won, held,
                           args.passes or arm["passes"], arm["seed"], args.out, "cycle")
    for model in models.values():
        model.to(args.device).eval()
    parts = {k: {name: odds(model, d["obs"]) for name, model in models.items()} for k, d in (("held", held), ("check", check))}
    teachers = {k: {name: average(p, *how) for name, how in TEACHERS.items()} for k, p in parts.items()}
    chosen = min(TEACHERS, key=lambda n: error(teachers["held"][n], held))
    now = lesson.board.network(lesson.OUT / "value.npz")
    today = odds(Flat(now).to(args.device), check["obs"])
    old = average(parts["check"], ["medium"], True)
    leads = {name: dict(old_teacher=hard.lead(check, chance(v), chance(old)), next_hard=hard.lead(check, chance(v), chance(today)))
             for name, v in teachers["check"].items()}
    result = dict(train=len(won), teacher=chosen, choosing={n: 1000 * error(v, held) for n, v in teachers["held"].items()},
                  teachers=leads, old_teacher=hard.lead(check, chance(old), chance(today)), goes_on=False)
    better = leads[chosen]["old_teacher"]
    result["better_teacher"] = bool(better["ci95"][0] > 0 and better["gain"] >= NEEDED)
    save_json(result, args.out / "teacher.json")
    print(json.dumps(result, indent=1), flush=True)
    if not (result["better_teacher"] or args.limit):
        return result

    names, flat = TEACHERS[chosen]
    path = args.out / "lessons.npy"
    if not path.exists():
        asked = {n: odds(models[n], train["obs"]) for n in {*names, *(["flat"] if flat else [])}}
        np.save(args.out / "lessons.part.npy", chance(average(asked, names, flat)).astype(np.float32))
        os.replace(args.out / "lessons.part.npy", path)
    target = torch.from_numpy(np.load(path)).to(args.device)
    pupils = {name: fit(f"lesson-{name}", Flat(now), train["obs"], target, held, args.passes or passes, 21, args.out, "cosine")
              for name, passes in LESSONS.items()}
    picked = min(pupils, key=lambda n: error(odds(pupils[n], held["obs"]), held))
    np.savez(args.out / "value.part.npz", **pupils[picked].net.cpu_weights())
    os.replace(args.out / "value.part.npz", args.out / "value.npz")
    result.update(lesson=picked, lessons={n: dict(next_hard=hard.lead(check, value := chance(odds(m, check["obs"])), chance(today)),
                                                  teacher=hard.lead(check, value, chance(teachers["check"][chosen])))
                                          for n, m in pupils.items()})
    lead = result["lessons"][picked]["next_hard"]
    result["goes_on"] = bool(lead["ci95"][0] > 0 and lead["gain"] >= NEEDED and not args.limit)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="use only this many training games. It never goes on")
    parser.add_argument("--passes", type=int, default=0, help="passes of every network, for a smoke test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=lambda x: Path(x).resolve(), default=OUT)
    args = parser.parse_args()
    if args.passes and not args.limit:
        parser.error("--passes is for smoke tests with --limit")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    result = run(args)
    save_json(result, args.out / "result.json")
    print(json.dumps(result, indent=1), flush=True)
    return 0 if result["goes_on"] or args.limit else hard.UNLUCKY


if __name__ == "__main__":
    sys.exit(main())
