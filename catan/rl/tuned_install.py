"""Install a frozen, passing v8 selection without changing automatic Hard selection."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from .model import load_model
from .search import JointSearch
from .trader_install_config import HARD_ORDER
from .v8_policy import DIGEST, PLAN, SOURCE, TRADE
from .v8_protocol import freeze


def _selection(run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("confirmation", {}).get("passed") is not True or summary.get("smoke"):
        raise ValueError("Expected a passing v8 confirmation")
    selected = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    index = summary["selected"]
    code = summary["code_sha256"]
    if (type(index) is not int or not 0 <= index < len(summary["finalists"])
            or not re.fullmatch("[0-9a-f]{64}", code) or summary["source_sha256"] != DIGEST):
        raise ValueError("Invalid v8 selection or source digest")
    point = selected["point"]
    if not isinstance(point, dict) or any(type(v) not in (int, float) for v in point.values()):
        raise ValueError("Invalid v8 point")
    # Recompute with the recorded PC digest. Compare canonical JSON so that
    # e.g. 6.0 and true cannot silently stand in for integer parameters.
    expected = freeze(point, code)
    if (summary["sha256"] != expected["sha256"]
            or any(json.dumps(record, sort_keys=True) != json.dumps(expected, sort_keys=True)
                   for record in (selected, summary["finalists"][index]))):
        raise ValueError("Frozen v8 selection or hash mismatch")
    return expected


def install(run: Path, name: str, root: Path = Path(".")) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or name.endswith("."):
        raise ValueError("Expected a single release name")
    selected = _selection(run)
    source = (root / SOURCE).read_bytes()
    if sha256(source).hexdigest() != DIGEST:
        raise ValueError("Source checkpoint SHA-256 mismatch")
    data = torch.load(BytesIO(source), map_location="cpu", weights_only=True)
    params = selected["parameters"]
    data["search"] = asdict(JointSearch(**(data["search"] | {k: params[k] for k in PLAN})))
    data["trade_search"] = "tuned"
    data["trade_settings"] = {"version": 1, **{k: params[k] for k in TRADE}}
    data["metrics"] = {"v8": selected}

    destination = root / "checkpoints" / name / "best.pt"
    destination.parent.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "pending.tmp"
        torch.save(data, pending)
        load_model(pending)
        destination.hardlink_to(pending)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    try:
        print(install(args.run, args.name))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print("In catan/rl/trader_install_config.py set")
    print(f"HARD_ORDER = {(args.name, *HARD_ORDER)!r}")


if __name__ == "__main__":
    main()
