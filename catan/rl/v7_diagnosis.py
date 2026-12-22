"""Reproduce the v6a held-out audit and matched CPU learning curves."""
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from catan.engine import Phase
from .model import load_model
from .train import save, save_json
from .v6_train import batches, train, warm_start

DATA = Path("runs/v7-data")
BASE = Path("checkpoints/v3a-combined/best.pt")
OUT = Path("runs/v7-diagnosis")


def shards(n: int) -> list[Path]:
    return sorted((DATA / str(n)).glob("*.npz"))


@torch.no_grad()
def measure(path: Path, paths: list[Path]) -> dict:
    model = load_model(path)
    records, values = [], []
    phases = list(Phase)
    for row in batches(paths.copy(), Random(38), 1024, "cpu"):
        logits, pred = model(row["obs"], row["mask"])
        values.append(torch.stack((pred, row["outcome"]), 1))
        use = row["searched"]
        y = row["target"][use]
        z = logits[use]
        phase = row["obs"][use, -7-len(phases):-7].argmax(1)
        setup = (phase == phases.index(Phase.SETUP_SETTLEMENT)) | (phase == phases.index(Phase.SETUP_ROAD))
        robber = phase == phases.index(Phase.ROBBER)
        ce = -(y * z.log_softmax(1).masked_fill(~z.isfinite(), 0)).sum(1)
        entropy = -torch.special.xlogy(y, y).sum(1)
        records.append(torch.stack((setup, robber, ce, entropy, z.argmax(1) == y.argmax(1)), 1))
    x = torch.cat(records)
    setup, robber = x[:, :2].bool().T
    stats = {}
    for name, rows in dict(all=x, setup=x[setup], robber=x[robber], main=x[~(setup | robber)]).items():
        ce, h, top = rows[:, 2:].mean(0).tolist()
        stats[name] = dict(n=len(rows), ce=ce, entropy=h, top=top)
    v, y = torch.cat(values).T
    bins = (v * 10).long().clamp_max(9)
    groups = []
    for i in range(10):
        use = bins == i
        if use.any():
            groups.append([int(use.sum()), v[use].mean().item(), y[use].mean().item()])
    return dict(**stats, mse=(v-y).square().mean().item(), predicted=v.mean().item(),
                actual=y.mean().item(), n=len(y), bins=groups,
                ece=sum(n * abs(p-a) for n, p, a in groups) / len(y))


def main() -> None:
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    results = {}
    held = shards(130)
    fit = shards(128)[::7] + shards(129)[::7]
    for path in (BASE, DATA / "gen91.pt", DATA / "gen130.pt"):
        results[path.stem] = measure(path, held)
        print(path, results[path.stem], perf_counter()-start, flush=True)
        save_json(results, OUT / "audit.json")
    for width, blocks in ((512, 4), (768, 6)):
        torch.manual_seed(38)
        model = warm_start(load_model(BASE), width, blocks)
        init = OUT / "init.pt"
        save(dict(model=model.state_dict(), arch=model.arch, hidden=width, search=asdict(model.search)), init)
        for lr in (3e-5, 1e-4, 3e-4):
            path = OUT / "fit.pt"
            for epoch in range(1, 7):
                stats = train(init if epoch == 1 else path, path, fit.copy(), epoch,
                              38 + epoch, "cpu", 1, 1024, lr)
                print(width, lr, epoch, stats, round(perf_counter()-start, 1), flush=True)
                if epoch in (1, 3, 6):
                    key = f"{width}-{lr}-{epoch}"
                    test = measure(path, held[::10])
                    training = measure(path, fit[::4])
                    print(key, training["all"], test["all"], test["mse"], flush=True)
                    results[key] = dict(test=test, train=training, stats=stats)
                    save_json(results, OUT / "audit.json")


if __name__ == "__main__":
    main()

