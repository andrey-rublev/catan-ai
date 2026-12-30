"""Build the live demo: the app's own page replaying a game between AIs, for anyone to watch in a browser with
nothing installed. GitHub Pages serves what this builds (see .github/workflows/demo.yml):

    python scripts/build_demo.py site            # needs Node, and `npm --prefix web ci` first
    python scripts/build_demo.py --record 11     # play and store another game, with the trained networks

There is no server behind the page, so what it would have said comes from docs/demo/game.json: the messages that
someone watching this game was sent, each with only what changed since the one before.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "docs/demo/game.json"
SHIM = ROOT / "docs/demo/demo.js"
BASE = "/catan-ai/"
PAGE = "https://andrey-rublev.github.io" + BASE
ABOUT = "Watch an AI that learned a Catan-style game from its own games play it, in your browser."
CRITICAL = f"""<script src="{BASE}demo.js"></script>
    <meta name="description" content="{ABOUT}" />
    <meta property="og:title" content="Catan AI" />
    <meta property="og:description" content="{ABOUT}" />
    <meta property="og:image" content="{PAGE}preview.jpg" />
    <meta property="og:url" content="{PAGE}" />
    <meta name="twitter:card" content="summary_large_image" />
"""


def record(seed: int) -> None:
    sys.path.insert(0, str(ROOT))
    from catan.server.room import Config, Room

    room = Room(Config(seats=["expert", "neural", "neural", "neural"], seed=seed, delay_ms=550), "DEMO", seed)
    first = room.message(None)
    if first["backends"] != ["portable"] * 4 and first["backends"] != ["torch"] * 4:
        raise SystemExit("Get the trained networks first: python -m catan.get_model")
    steps, before = [first], first
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
        now = room.message(None)
        steps.append({key: value for key, value in now.items() if key not in before or before[key] != value})
        before = now
    GAME.parent.mkdir(parents=True, exist_ok=True)
    GAME.write_text(json.dumps(steps, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(steps)} messages, {before['turn']} turns, points {before['scores']}")


def build(site: Path) -> None:
    npx = shutil.which("npx")
    if not npx:
        raise SystemExit("Install Node.js to build the page.")
    subprocess.run([npx, "vite", "build", "--configLoader", "native", "--base", BASE, "--outDir", str(site.resolve()),
                    "--emptyOutDir"], cwd=ROOT / "web", check=True)
    # Vite moves the addresses that it knows about. These are plain text in the code.
    for script in (site / "assets").glob("*.js"):
        text = script.read_text(encoding="utf-8")
        for picture in ("/crest.svg", "/beacon.svg"):
            for quote in "\"'`":
                text = text.replace(quote + picture + quote, quote + BASE + picture[1:] + quote)
        script.write_text(text, encoding="utf-8")
    page = site / "index.html"
    html = page.read_text(encoding="utf-8")
    if html.count("<script") != 1:
        raise SystemExit("The page has changed: the demo expects one script.")
    page.write_text(html.replace("<script", CRITICAL + "    <script", 1), encoding="utf-8")
    for name in ("manifest.webmanifest", "sw.js", "offline.html"):  # They are for the app itself.
        (site / name).unlink(missing_ok=True)
    page.write_text("\n".join(line for line in page.read_text(encoding="utf-8").splitlines()
                              if 'rel="manifest"' not in line) + "\n", encoding="utf-8")
    shutil.copy(SHIM, site)
    shutil.copy(GAME, site)
    shutil.copy(ROOT / "docs/img/demo/preview.jpg", site)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("site", type=Path, nargs="?", help="Folder to build the page in. Its contents are replaced")
    parser.add_argument("--record", type=int, metavar="SEED", help="Play a new game first")
    args = parser.parse_args()
    if args.record is None and not args.site:
        parser.error("name a folder, or --record a game")
    if args.record is not None:
        record(args.record)
    if args.site:
        build(args.site)


if __name__ == "__main__":
    main()
