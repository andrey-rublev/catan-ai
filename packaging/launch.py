"""Console entry point for the one-folder Windows distribution."""
import argparse
import asyncio
from multiprocessing import freeze_support
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Tidehold locally")
    parser.add_argument("--no-browser", action="store_true", help="Only start the local server")
    args = parser.parse_args()

    # The app folder may be read-only. Keep the history in the player's profile.
    home = Path(os.environ["LOCALAPPDATA"]) / "Tidehold"
    home.mkdir(parents=True, exist_ok=True)
    os.chdir(home)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    from catan.server.__main__ import serve
    print("Keep this window open to play. Press Ctrl+C to stop Tidehold.")
    asyncio.run(serve(not args.no_browser))


if __name__ == "__main__":
    freeze_support()
    main()
