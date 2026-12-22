"""Fixed design and single-core feasibility screen for Task 36."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from .combined_search import SCREEN_GAMES, SCREEN_SEED
from .distilled_audit import timing, valid_timing
from .league import export
from .rollout_finish import BASE, SOURCE
from .search import JointSearch
from .train import save, save_json, worker_pool

TIMER_SEED = SCREEN_SEED + SCREEN_GAMES
BOARDS = (24, 48, 96, 160)
DEFAULT = JointSearch(**asdict(BASE))
FAST = dict(finalists=2, reply_sites=2, reply_paths=1)
PAIR = replace(DEFAULT, tile=True, balanced_opening="rival_blend")
TRIPLE = replace(PAIR, endgame="rollout_12")
CONTROLS = {
    "pair": PAIR, "triple": TRIPLE,
    "fast_pair": replace(PAIR, **FAST),
    "fast_triple": replace(TRIPLE, samples=2, **FAST),
}
FALLBACK = replace(DEFAULT, tile=True, draft_weight=.004)


def latin() -> dict[str, JointSearch]:
    """Stratify each numeric or binary dimension independently."""
    rng = np.random.default_rng(35)
    # Plain Python scalars keep the resulting checkpoint weights-only loadable.
    rows = ((np.stack([rng.permutation(12) for _ in range(9)]) + .5) / 12).T.tolist()
    return {
        f"L{i:02}": replace(
            DEFAULT, top_k=2 + int(3*k), samples=3 + int(4*n),
            prior=round(.045 + .07*p, 6), temperature=round(.75 + .5*t, 6),
            close_gap=round(.025 + .04*g, 6), draft_weight=round(.004 + .008*d, 6),
            defense_vp=7 + int(3*v), tile=bool(r >= .5),
            balanced_opening="rival_blend" if blend >= .5 else True, **FAST)
        for i, (k, n, p, t, g, d, v, r, blend) in enumerate(rows, 1)
    }


def digests() -> dict:
    code = sha256()
    for name in ("joint_search", "search", "adaptive", "forecast", "draft", "endgame",
                 "robber_pressure", "tree", "model", "rollout"):
        code.update(Path(__file__).with_name(name + ".py").read_text(encoding="utf8").encode())
    return dict(champion_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                planner_sha256=code.hexdigest())


def fits(times: dict) -> bool:
    if not valid_timing(times, TIMER_SEED):
        raise ValueError("Invalid timing sample")
    return times["p95"] < 50 and times["first_p95"] < 600


def measure(output: Path) -> None:
    import torch
    torch.set_num_threads(1)
    output.mkdir(exist_ok=False)
    report = digests()
    champion = export(SOURCE, output / "champion.npz")
    if champion.search != BASE:
        raise ValueError("Unexpected source settings")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    rows = {}
    with worker_pool(1) as pool:
        def record(name: str, cfg: JointSearch) -> None:
            checkpoint = output / "timing.pt"
            save({**data, "search": asdict(cfg)}, checkpoint)
            times = pool.submit(timing, checkpoint, TIMER_SEED).result()
            rows[name] = dict(search=asdict(cfg), latency_ms=times)
            print(name, times["p95"], times["first_p95"], fits(times), flush=True)
            save_json(dict(**report, rows=rows), output / "timings.json")

        for key, config in (CONTROLS | latin()).items():
            record(key, config)
        if not any(fits(rows[k]["latency_ms"]) for k in ("fast_pair", "fast_triple")):
            record("light_tile", FALLBACK)
    if report != digests():
        raise ValueError("Source changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    measure(parser.parse_args().output)
