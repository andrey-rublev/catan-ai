"""Build Tidehold with the repo venv. --dry-run only prints the input plan."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web/dist"
MODEL = Path("checkpoints/v3a-combined/hard.npz")
SERVER_DATA = [Path("catan/server/puzzles.json")]
WORK = ROOT / "build/tidehold"
OUTPUT = ROOT / "dist/Tidehold"
EXCLUDE = ["torch", "playwright", "catan.bridge", "catan.server.bridge", "catan.rl.model",
           "pytest", "tkinter"]


def files() -> list[Path]:
    # Include the stable entry points even before Vite has emitted hashed assets.
    public = WEB.parent / "public"
    bundle = {WEB / "index.html"}
    bundle.update(WEB / p.relative_to(public) for p in public.rglob("*") if p.is_file())
    bundle.update(p for p in (WEB / "assets").rglob("*") if p.is_file())
    return [MODEL, MODEL.with_suffix(".json"), *sorted(p.relative_to(ROOT) for p in bundle)]


def run(*args: str) -> None:
    subprocess.run(args, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(dict(entry="packaging/launch.py", exclude=EXCLUDE,
                              server_data=[p.as_posix() for p in SERVER_DATA],
                              files=[p.as_posix() for p in files()]), indent=2))
        return
    if sys.platform != "win32":
        parser.error("Build the Windows distribution on Windows")
    run("npm.cmd", "--prefix", "web", "ci")
    run("npm.cmd", "--prefix", "web", "run", "build")
    run(sys.executable, "-m", "catan.rl.portable", "--output", str(MODEL))

    options = []
    for path in [*files(), *SERVER_DATA]:
        options.extend(["--add-data", f"{ROOT / path}:{path.parent.as_posix()}"])
    for module in EXCLUDE:
        options.extend(["--exclude-module", module])
    run(sys.executable, "-m", "PyInstaller", "--onedir", "--name", "Tidehold",
        "--workpath", str(WORK), "--specpath", str(WORK), "--distpath", str(OUTPUT.parent),
        "--paths", str(ROOT), "--noupx", *options, "packaging/launch.py")
    size = sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file())
    print(f"{OUTPUT} ({size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
