"""Entry point of the Windows app. It opens Catan AI in a window of its own."""
import argparse
import asyncio
from multiprocessing import freeze_support
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Catan AI on this computer")
    parser.add_argument("--no-browser", action="store_true", help="Only start the local server, on port 8000")
    args = parser.parse_args()
    from catan import desktop
    if not args.no_browser:
        desktop.main()
        return

    desktop.HOME.mkdir(parents=True, exist_ok=True)
    os.chdir(desktop.DATA)
    if sys.stderr is None:
        sys.stdout = sys.stderr = open(desktop.LOG, "a", encoding="utf-8", buffering=1)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from catan.server.__main__ import serve
    asyncio.run(serve(False))


if __name__ == "__main__":
    freeze_support()
    main()
