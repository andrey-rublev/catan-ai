"""Interrupt after a committed update and compare all decisions and outcomes."""
from pathlib import Path
from unittest.mock import patch

from . import v8


def deterministic(result: dict) -> dict:
    """Exclude measured time only. The pinned audit runs on both paths."""
    def normalize(value):
        if isinstance(value, list):
            return [normalize(x) for x in value]
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()
                    if k not in ("elapsed", "seconds", "p95") and not k.endswith("_seconds")}
        return value

    return normalize(result)


def main() -> None:
    cfg = v8.Settings(workers=2, smoke=True)
    run, control = "v8-smoke", "v8-smoke-control"
    logs = Path("runs") / run
    write = v8._history

    def interrupt(folder: Path, rows: list[dict]) -> None:
        if len(rows) == 1:
            raise InterruptedError("after progress.json, before CSV repair")
        write(folder, rows)

    if not (logs / "progress.json").exists():
        with patch.object(v8, "_history", interrupt):
            try:
                v8.pipeline(cfg, run)
            except InterruptedError as error:
                print("Interrupted", error, flush=True)
            else:
                raise AssertionError("Missing interruption")
    resumed = v8.pipeline(cfg, run)
    reference = v8.pipeline(cfg, control)
    assert deterministic(resumed) == deterministic(reference)
    other = Path("runs") / control
    for path in [*sorted((logs / "boards").glob("*.json")), logs / "parameters.json",
                 logs / "selected.json"]:
        assert deterministic(v8._read(path)) == deterministic(v8._read(other / path.relative_to(logs)))
    assert resumed["generations"] == 2 and not resumed["confirmation"]["passed"]
    print("Exact match excluding measured times", resumed["sha256"])


if __name__ == "__main__":
    main()
