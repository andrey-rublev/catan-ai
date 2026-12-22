"""Run, interrupt after the first commit, and compare to an uninterrupted control."""
from pathlib import Path
from unittest.mock import patch

from . import v7


def main() -> None:
    import torch

    cfg = v7.Settings(device="cpu", workers=2, games=2, generations=2, interval=2,
                      gate_games=4, screen_games=4, batch=128, smoke=True)
    run = "v7-smoke"
    control = "v7-smoke-control"
    csv = v7._csv

    def stop(logs: Path, rows: list[dict]) -> None:
        if len(rows) == 1:
            raise InterruptedError("after progress.json, before CSV")
        csv(logs, rows)

    if not (Path("runs") / run / "progress.json").exists():
        try:
            with patch.object(v7, "_csv", stop):
                v7.pipeline(cfg, run)
        except InterruptedError as exc:
            print("Simulated interruption", exc, flush=True)
    a = v7.pipeline(cfg, run)
    b = v7.pipeline(cfg, control)
    assert a["selected"] == b["selected"] == 2
    left, right = (torch.load(Path("runs") / name / "2/candidate.pt", weights_only=True)
                   for name in (run, control))
    for key in ("model", "learner", "optimizer", "margin", "steps"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    print("Exact match for EMA, learner, optimizer, margin and steps")


if __name__ == "__main__":
    main()
