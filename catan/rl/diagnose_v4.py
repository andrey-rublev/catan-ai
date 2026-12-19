"""Reproduce the v4a policy drift, replay and raw strength checks on CPU."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tree
from .expert import Sampling, _shard, learn
from .league import Player, export, match
from .search import SearchConfig
from .train import worker_pool


def diagnose(evidence: Path, workers: int) -> None:
    import torch
    from torch.nn import functional as F
    from .model import load_model

    torch.set_num_threads(1)
    source = Path("checkpoints/v3a/best.pt")
    with (evidence / "generations.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for key in ("wins", "decisions", "value_mse", "policy_ce"):
        values = [float(row[key]) for row in rows]
        print(key, "min/mean/max", min(values), np.mean(values), max(values))

    shards = [evidence / "play-53" / f"{i:06}.npz" for i in (0, 16)]
    with TemporaryDirectory() as folder, worker_pool(workers) as pool:
        dest = Path(folder)
        ref = export(source, dest / "v3a.npz")
        old = export(Path("checkpoints/v2a/best.pt"), dest / "v2a.npz")
        cfg = Sampling(32, 16, .24, .12, .18, SearchConfig(worlds=2, simulations=4, seed=8311))
        children = tree._children
        counts = dict(own=0, other=0, terminal=0)

        def observe(bot, game, player):
            leaves = children(bot, game, player)
            for leaf in leaves:
                key = "own" if leaf.current_player == player else "other"
                counts["terminal" if leaf.is_over else key] += 1
            return leaves

        samples = []
        for shard in shards:
            first = 11_053_000_000 + int(shard.stem)
            regenerated = dest / shard.name
            with patch.object(tree, "_children", observe):
                _shard(regenerated, range(first, first + 16), Player(ref.weights, cfg.search),
                       (Player(), old, ref), cfg)
            with np.load(shard) as data, np.load(regenerated) as replay:
                for key in ("obs", "mask", "seat", "outcome"):
                    np.testing.assert_array_equal(data[key], replay[key])
                print(shard, "max target difference", np.max(np.abs(data["target"] - replay["target"])))
                samples.append(dict(data))
        x, mask, target, outcome = (torch.from_numpy(np.concatenate([s[k] for s in samples]))
                                    for k in ("obs", "mask", "target", "outcome"))
        print("leaves", counts, "rows", len(x), "illegal mass", target[~mask].sum().item(),
              "outcome mean", outcome.mean().item())
        replay_path = dest / "replay.pt"
        learn(source, replay_path, shards, 53, "cpu", SearchConfig(), epochs=1, batch=1024,
              lr=2e-5, value_weight=1.)
        with torch.no_grad():
            for f in (source, evidence / "gen-1.pt", evidence / "gen-53.pt", replay_path):
                model = load_model(f)
                weights = torch.nn.utils.parameters_to_vector(model.parameters())
                logits, value = model(x, mask)
                logp = logits.masked_fill(~mask, -1e9).log_softmax(-1)
                if f == source:
                    original, anchor = weights, logp
                print(f, model.search, "relative L2", float((weights - original).norm() / original.norm()),
                      "KL", float(F.kl_div(logp, anchor, log_target=True, reduction="batchmean")),
                      "greedy change", float((logp.argmax(-1) != anchor.argmax(-1)).float().mean()),
                      "target KL", float(F.kl_div(logp, target, reduction="batchmean")),
                      "MSE", float(F.mse_loss(value, outcome)), flush=True)
                raw = Player(export(f, dest / f"{f.stem}.npz").weights)
                players = dict(candidate=raw, heuristic=Player(), raw=Player(ref.weights))
                match(pool, workers, players, ["candidate"] + ["heuristic"] * 3, 800, 5_200_000_000)
                if f.parent == evidence:
                    match(pool, workers, players, ["candidate"] + ["raw"] * 3, 400, 5_250_000_000)
                    match(pool, workers, players, ["candidate"] + ["raw"] * 3, 1600, 5_700_000_000)
                    players.update(candidate=Player(raw.weights, ref.search), v3a=ref)
                    match(pool, workers, players, ["candidate"] + ["v3a"] * 3, 320, 5_750_000_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("runs/v4a-pc"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    diagnose(args.evidence, args.workers)
