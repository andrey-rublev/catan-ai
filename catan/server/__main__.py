import argparse
import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import webbrowser

import uvicorn

from .app import DIST, create_app


def prepare_web() -> None:
    web = DIST.parent
    index = DIST / "index.html"
    sources = [p for p in web.iterdir() if p.is_file()]
    sources.extend(p for p in (web / "public").rglob("*") if p.is_file())
    if index.exists() and all(p.stat().st_mtime <= index.stat().st_mtime for p in sources):
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Install Node.js with npm to build the Tidehold web app.")
    if not (web / "node_modules" / ".bin" / "vite").exists():
        subprocess.run([npm, "ci"], cwd=web, check=True)
    subprocess.run([npm, "run", "build"], cwd=web, check=True)


async def serve(launch: bool) -> None:
    # Mount static files after a possible first build.
    saves = os.getenv("TIDEHOLD_SAVES")
    application = create_app(Path(saves) if saves else None)
    server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=8000))
    serving = asyncio.create_task(server.serve())
    if launch:
        while not server.started and not serving.done():
            await asyncio.sleep(.05)
        if server.started:
            await asyncio.to_thread(webbrowser.open, "http://127.0.0.1:8000/")
    await serving


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Tidehold locally")
    parser.add_argument("--open", action="store_true", help="Build if needed and open the browser")
    args = parser.parse_args()
    if args.open:
        prepare_web()
    asyncio.run(serve(args.open))


if __name__ == "__main__":
    main()
