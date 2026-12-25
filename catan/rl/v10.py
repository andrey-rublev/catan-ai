"""Tune a hash-pinned released trader. Repeat the command to resume."""
import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from . import v8, v8_play
from .search import load_config
from .train import run_directory, save
from .v7 import _digest, _read, save_json
from .v8 import _generation, _manifest
from .v10_policy import Champion, active, board, planner, settings, timing


class Settings(v8.Settings):
    def seed(self, start: int, index: int = 0) -> int:
        return super().seed(start, index) + 10**12


def freeze(point: dict, code: str, *, player: Champion, digest: str) -> dict:
    payload = dict(champion=player.name, source_sha256=digest, code_sha256=code,
                   point=point, parameters=player.decode(point))
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(**payload, sha256=sha256(raw).hexdigest())


def passed(cfg: Settings, confirmation: dict, *, name: str) -> bool:
    if cfg.smoke:
        return False
    hard, medium, control, times = (confirmation[k] for k in
                                    ("champion", "heuristic", "control", "timing"))
    return (hard["seed"] == cfg.seed(v8.HEAD) and hard["opponent"] == name
            and hard["games"] == 4800 and 1259 <= hard["wins"] <= 4800
            and medium["seed"] == control["seed"] == cfg.seed(v8.MEDIUM)
            and medium["opponent"] == control["opponent"] == "heuristic"
            and all(r["games"] == 2400 and 0 <= r["wins"] <= 2400 for r in (medium, control))
            and medium["wins"] >= control["wins"] - 24
            and times["seed"] == cfg.seed(v8.TIMER) and times["games"] == 20
            and all(times[k]["n"] > 0 and 0 <= times[k]["p95"] < 50 for k in ("trade", "build")))


def _checkpoint(logs: Path, source: Path, player: Champion, selected: dict) -> str:
    import torch
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != selected["source_sha256"]:
        raise ValueError("Champion SHA-256 mismatch")
    data = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    values = selected["parameters"]
    data.update(search=asdict(planner(values, player.search)), trade_search="tuned",
                trade_settings=settings(values), metrics={"v10": selected})
    save(data, logs / "best.pt")
    return "best.pt"


def _match(pool, player: Champion, seed: int, boards: int, point: dict | None,
           opponent: dict | None = None, heuristic: bool = False, **kwargs) -> dict:
    result = v8_play.match(pool, player, seed, boards, point, opponent, heuristic, **kwargs)
    if opponent is None and not heuristic:
        result["opponent"] = player.name
    return result


def _step(pool, cfg: Settings, player: Champion, rows: list[dict], logs: Path) -> None:
    _generation(pool, cfg, player, rows, logs)
    rows[-1]["champion"] = player.name


def pipeline(cfg: Settings, run: str, source: Path, digest: str, root: Path = Path(".")) -> dict:
    import torch
    torch.set_num_threads(1)
    run_directory(root, run)
    source = (root / source).resolve()
    digest = digest.lower()
    if _digest(source) != digest:
        raise ValueError("Champion SHA-256 mismatch")
    tuned = active(load_config(torch.load(source, map_location="cpu", weights_only=True)["search"]))
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / "v10.json"

    def manifest(config: Settings, checkpoint: Path) -> dict:
        with patch.multiple(v8, DIGEST=digest, ACTIVE=tuned):
            spec = _manifest(config, checkpoint)
        return dict(**spec, champion=source.parent.name or source.stem)

    spec = manifest(cfg, source)
    if path.exists():
        if _read(path) != spec:
            raise ValueError("Settings or inputs changed")
    elif any(p.name not in ("train.log", "v10.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, path)
    player = Champion.export(source, logs / "champion.npz")
    if _read(logs / "champion.json")["source_sha256"] != digest:
        raise ValueError("Exported champion changed")

    # Scope the v8 bindings to this single-run CLI. Keep its progress commits,
    # screening, confirmation journals and timing lifecycle intact.
    with patch.object(v8_play, "board", board), patch.multiple(
        v8, SOURCE=source, ACTIVE=tuned, _manifest=manifest, _initialize=lambda *_: (player, spec),
        _generation=_step, match=_match, timing=timing, parameters=player.decode,
        freeze=partial(freeze, player=player, digest=digest),
        passed=partial(passed, name=player.name), _checkpoint=_checkpoint,
    ):
        return v8.pipeline(cfg, run, root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--champion", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--hours", type=float, default=20.)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, digest = args.champion
    result = pipeline(Settings(args.workers, args.hours, args.smoke), args.run, Path(source), digest)
    print(f"Finished {result['generations']} iterations, selected={result['sha256']}, "
          f"passed={result['confirmation']['passed']}, checkpoint={result['checkpoint']}")


if __name__ == "__main__":
    main()
