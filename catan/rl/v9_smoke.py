"""Interrupt an atomic commit, resume, and compare with a clean CPU control."""
from pathlib import Path
from unittest.mock import patch

from . import v9


def main() -> None:
    import torch

    cfg = v9.Settings(device="cpu", workers=3, games=3, generations=2, interval=1,
                      gate_games=4, screen_games=4, batch=128, smoke=True)
    run, control = "v9-smoke", "v9-smoke-control"
    csv = v9._csv

    def interrupt(logs: Path, rows: list[dict]) -> None:
        if len(rows) == 1:
            raise InterruptedError("after generation one, before CSV")
        csv(logs, rows)

    if not (Path("runs") / run / "progress.json").exists():
        try:
            with patch.object(v9, "_csv", interrupt):
                v9.pipeline(cfg, run)
        except InterruptedError as exc:
            print("Interrupted", exc, flush=True)
    a, b = (v9.pipeline(cfg, name) for name in (run, control))
    assert a["finalists"] == b["finalists"] and a["sha256"] == b["sha256"]
    roots = [Path("runs") / name for name in (run, control)]
    for generation in ("1", "2"):
        states = [torch.load(root / generation / "candidate.pt", weights_only=True) for root in roots]
        torch.testing.assert_close(*states, rtol=0, atol=0)
    for key in ("rows", "screens"):
        assert [r["wins"] for r in a[key]] == [r["wins"] for r in b[key]]
    for board in (roots[0] / "boards").glob("*.json"):
        assert v9._read(board)["winners"] == v9._read(roots[1] / "boards" / board.name)["winners"]
    assert not any((root / "best.pt").exists() for root in roots)
    print("Exact training state, freezes and match results", a["sha256"])


if __name__ == "__main__":
    main()
