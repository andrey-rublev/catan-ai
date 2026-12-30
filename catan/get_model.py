"""Download the trained networks behind Hard, Expert and the coach, about 17 MB.

    python -m catan.get_model

They come from this project's releases, are checked against their SHA-256 and go in ``checkpoints/``.
"""
from hashlib import sha256
from pathlib import Path
import sys
import urllib.request

NAME = "v12a-taught"
URL = f"https://github.com/andrey-rublev/catan-ai/releases/download/hard-{NAME}/"
FILES = {
    "hard.json": "4b799cb2f1c3d2cd1440818bcb63f4e7b9dcb19ca87b4a0e6bc688bf1fa1eda8",
    "hard.npz": "79ab45a8b3abaf40504f6e6553a291500ab26d1a0bc63261d90973764ffe6e3c",
}


def fetch(folder: Path, url: str = URL) -> list[str]:
    """Get the files that are missing or damaged. The app only takes a model whose two files are both there."""
    folder.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, digest in FILES.items():
        path = folder / name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(url + name, timeout=60) as answer:
            data = answer.read()
        if sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{name} is not the file this version expects. Try again, or update the project.")
        part = path.with_name(name + ".part")
        part.write_bytes(data)
        part.replace(path)
        fetched.append(name)
    return fetched


def main() -> int:
    folder = Path(__file__).resolve().parents[1] / "checkpoints" / NAME
    try:
        fetched = fetch(folder)
    except (OSError, RuntimeError) as error:
        print(f"Could not get the model: {error}", file=sys.stderr)
        return 1
    print(f"Hard is ready in {folder}" if fetched else f"Hard was already in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
