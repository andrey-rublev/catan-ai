"""Offline recipe check against three original serving bots. No selection."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .evaluate import wilson
from .league import export
from .train import save_json, worker_pool
from .v7 import Settings, _field, _read

SEED = 9_700_000_000
OUT = Path("runs/v7-sanity")


def main() -> None:
    import torch
    from .v7_diagnosis import BASE, measure, shards
    from .v7_train import train

    cfg = Settings(device="cpu", workers=6)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    path = OUT / "candidate.pt"
    record = OUT / "sanity.json"
    if not record.exists():
        stats = train(cfg, BASE, path, shards(128) + shards(129), 1, 38, passes=cfg.passes)
        print(stats, flush=True)
        data = dict(training=stats, audit=measure(path, shards(130)), results=[],
                    sha256=sha256(path.read_bytes()).hexdigest())
        print(data["audit"], flush=True)
        save_json(data, record)
    data = _read(record)
    if sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        raise ValueError("Candidate changed")
    player = export(path, OUT / "candidate.npz")
    champion = export(BASE, OUT / "base.npz")
    start = perf_counter()
    with worker_pool(cfg.workers) as pool:
        for i in range(len(data["results"]), 10):
            result = _field(pool, cfg, player, champion, 240, SEED + i * 60)
            data["results"].append(result)
            games = sum(r["games"] for r in data["results"])
            wins = sum(r["wins"] for r in data["results"])
            low, high = wilson(wins, games)
            data.update(games=games, wins=wins, low=low, high=high, rate=wins/games,
                        seconds=sum(r["seconds"] for r in data["results"]))
            save_json(data, record)
            print(wins, games, low, high, round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
