"""Predeclared board allocation, selection identity and promotion criteria."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

from .evaluate import wilson
from .v7 import STRIDE, check_ranges
from .v8_policy import DIGEST, parameters
from .v8_spsa import BATCH

TRAIN, CHECK, SCREEN, HEAD, MEDIUM, TIMER = (10**12 + i * 10**9 for i in (0, 20, 40, 60, 61, 62))
MAX_STEPS = 9999


@dataclass(frozen=True)
class Settings:
    workers: int = 6
    hours: float = 20.
    smoke: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.workers <= 28 or not (isfinite(self.hours) and self.hours > 0):
            raise ValueError("Invalid worker count or budget")
        check_ranges(self.ranges())

    def seed(self, start: int, index: int = 0) -> int:
        return start + index * STRIDE + (100_000_000_000 if self.smoke else 0)

    def ranges(self) -> list[range]:
        return [range(self.seed(start), self.seed(start, blocks)) for start, blocks in (
            (TRAIN, MAX_STEPS), (CHECK, MAX_STEPS // self.interval),
            (SCREEN, 3), (HEAD, 1), (MEDIUM, 1), (TIMER, 1))]

    @property
    def interval(self) -> int:
        return 2 if self.smoke else 16

    @property
    def boards(self) -> int:
        return 2 if self.smoke else BATCH // 6

    @property
    def check_boards(self) -> int:
        return 1 if self.smoke else 160

    @property
    def screen_boards(self) -> int:
        return 1 if self.smoke else 300


def freeze(point: dict, code: str) -> dict:
    payload = dict(source_sha256=DIGEST, code_sha256=code, point=point, parameters=parameters(point))
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(**payload, sha256=sha256(raw).hexdigest())


def passed(cfg: Settings, confirmation: dict) -> bool:
    if cfg.smoke:
        return False
    hard, medium, control, timing = (confirmation[k] for k in
                                     ("champion", "heuristic", "control", "timing"))
    if not (hard["seed"] == HEAD and hard["games"] == 4800 and hard["opponent"] == "v6a-trader"
            and medium["seed"] == control["seed"] == MEDIUM
            and medium["opponent"] == control["opponent"] == "heuristic"
            and medium["games"] == control["games"] == 2400
            and timing["seed"] == TIMER and timing["games"] == 20):
        return False
    return (all(0 <= row["wins"] <= row["games"] for row in (hard, medium, control))
            and wilson(hard["wins"], 4800)[0] > .25
            and medium["wins"] >= control["wins"] - 24
            and all(timing[k]["n"] > 0 and 0 <= timing[k]["p95"] < 50 for k in ("trade", "build")))
