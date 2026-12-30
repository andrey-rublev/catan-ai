"""Build Catan AI with the repo venv. --dry-run only prints the input plan."""
import argparse
from importlib.metadata import distributions
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from catan.rl.trader_install_config import HARD_ORDER

WEB = ROOT / "web/dist"
MODEL = Path("checkpoints") / HARD_ORDER[0] / "hard.npz"
NEGOTIATION = ["catan.rl.trade_search", "catan.rl.trade_search_value", "catan.rl.offers"]
SERVER_DATA = [Path("catan/server/puzzles.json"), Path("catan/rl/offer_replies.json"),
               Path("catan/rl/offer_rank.npz"), Path("catan/rl/offer_mixed.json"),
               Path("catan/table/windows_speech.ps1")]
LIBRARY = Path("catan/rl/native_rollout.dll")  # Compiled rollouts. Without them the app plays more slowly and Expert plays as Hard.
# The camera and Whisper need model files that this build leaves out, so their large packages stay out too.
EXCLUDE = ["cv2", "faster_whisper", "torch", "playwright", "catan.bridge", "catan.server.bridge", "catan.rl.model",
           "pytest", "tkinter"]


def files() -> list[Path]:
    # Include the stable entry points even before Vite has emitted hashed assets.
    public = WEB.parent / "public"
    bundle = {WEB / "index.html"}
    bundle.update(WEB / p.relative_to(public) for p in public.rglob("*") if p.is_file())
    bundle.update(p for p in (WEB / "assets").rglob("*") if p.is_file())
    return [MODEL, MODEL.with_suffix(".json"), *sorted(p.relative_to(ROOT) for p in bundle)]


def licenses(folder: Path) -> str:
    """The license texts of everything the app brings along. Build tools that stay out are named too, which does no harm."""
    texts = {}
    for package in distributions():
        for file in package.files or []:
            if file.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")) and (path := Path(file.locate())).is_file():
                texts[f"{package.metadata['Name']} {package.version}: {file.name}"] = path
    for path in sorted((folder / "node_modules").glob("**/package.json")):
        about = json.loads(path.read_text(encoding="utf-8"))
        if about.get("name") in ("react", "react-dom", "scheduler", "lucide-react", "@fontsource-variable/fraunces",
                                 "@fontsource-variable/nunito-sans"):
            for file in path.parent.glob("LICENSE*"):
                texts[f"{about['name']} {about['version']}: {file.name}"] = file
    texts["Python: LICENSE.txt"] = Path(sys.base_prefix, "LICENSE.txt")
    return "\n\n".join(f"{'=' * 80}\n{name}\n{'=' * 80}\n{path.read_text(encoding='utf-8', errors='replace').strip()}"
                       for name, path in sorted(texts.items()) if path.is_file()) + "\n"


def run(*args: str) -> None:
    subprocess.run(args, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT,
                        help="Parent of build/ and dist/ for an isolated build")
    parser.add_argument("--skip-install", action="store_true", help="Reuse installed web dependencies")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(dict(entry="packaging/launch.py", exclude=EXCLUDE, hidden=NEGOTIATION,
                              server_data=[p.as_posix() for p in SERVER_DATA], library=LIBRARY.as_posix(),
                              files=[p.as_posix() for p in files()]), indent=2))
        return
    if sys.platform != "win32":
        parser.error("Build the Windows distribution on Windows")
    work = args.output_root.resolve() / "build/catan-ai"
    output = args.output_root.resolve() / "dist/Catan AI"
    if not args.skip_install:
        run("npm.cmd", "--prefix", "web", "ci")
    run("npm.cmd", "--prefix", "web", "run", "build")
    if (ROOT / MODEL).with_name("best.pt").exists():
        run(sys.executable, "-m", "catan.rl.portable", "--output", str(MODEL))
    elif not (ROOT / MODEL).exists():
        parser.error("Get the model first: python -m catan.get_model")
    # A library in use, by a running match for example, cannot be replaced. Keep it if it matches its source.
    current = "from catan.rl import native; raise SystemExit(native._LIB is None)"
    if subprocess.run([sys.executable, "-c", current], cwd=ROOT).returncode:
        run(sys.executable, "-m", "catan.rl.native")

    options = []
    for path in [*files(), *SERVER_DATA, LIBRARY]:
        options.extend(["--add-data", f"{ROOT / path}:{path.parent.as_posix()}"])
    for module in EXCLUDE:
        options.extend(["--exclude-module", module])
    for module in NEGOTIATION:
        options.extend(["--hidden-import", module])
    run(sys.executable, "-m", "PyInstaller", "--onedir", "--name", "Catan AI",
        "--workpath", str(work), "--specpath", str(work), "--distpath", str(output.parent),
        "--paths", str(ROOT), "--noupx", "--noconfirm", "--windowed", "--icon", str(ROOT / "catan/desktop.ico"), *options, "packaging/launch.py")
    (output / "LICENSE.txt").write_text((ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
    (output / "Third-party licenses.txt").write_text(licenses(ROOT / "web"), encoding="utf-8")
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    print(f"{output} ({size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
