"""Play three whole browser games at once against a copy of the built Windows app.

The copy runs from a path with a space, with a clean profile and no Python on PATH, as it
would on a player's machine. Requires a free port 8000 and Playwright Chromium.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000/"
MODES = ("mouse", "phone", "keyboard")


def wait_ready(process: subprocess.Popen) -> float:
    start = perf_counter()
    while process.poll() is None and perf_counter() - start < 60:
        try:
            with urlopen(URL, timeout=1) as response:
                if b"Catan AI" in response.read():
                    return perf_counter() - start
        except OSError:
            sleep(.05)
    raise RuntimeError("Catan AI failed to start")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=ROOT / "dist/Catan AI", help="Built app folder")
    parser.add_argument("--level", choices=("neural", "expert"), default="neural",
                        help="Opponents: neural is Hard")
    args = parser.parse_args()
    try:
        urlopen(URL, timeout=1).close()
    except OSError:
        pass
    else:
        parser.error("port 8000 is already serving something")

    with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        app = Path(temp) / "My Games" / "Catan AI"
        shutil.copytree(args.app, app)
        profile = Path(temp) / "profile"
        profile.mkdir()
        windows = os.environ["SystemRoot"]
        env = dict(SystemRoot=windows, PATH=rf"{windows}\System32", LOCALAPPDATA=str(profile),
                   TEMP=temp, TMP=temp)
        log = Path(temp) / "app.log"
        with log.open("wb") as output, subprocess.Popen(
                [app / "Catan AI.exe", "--no-browser"], env=env, cwd=temp,
                stdout=output, stderr=subprocess.STDOUT) as process:
            try:
                print(f"Ready in {wait_ready(process):.2f} s", flush=True)
                tests = [subprocess.Popen(
                    [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
                     f"--basetemp={Path(temp) / mode}",
                     "tests/app_soak/test_app_soak_browser.py", "-k", f"soak_browser and {mode}"],
                    cwd=ROOT, env=dict(os.environ, TIDEHOLD_URL=URL, APP_SOAK_BROWSER="1",
                                       TIDEHOLD_LEVEL=args.level),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace") for mode in MODES]
                failed = 0
                for mode, test in zip(MODES, tests):
                    text = test.communicate()[0]
                    failed += test.returncode != 0
                    print(f"== {mode}: exit {test.returncode}\n{text[-2500:]}", flush=True)
                alive = process.poll() is None
            finally:
                process.terminate()
        saved = list((profile / "Catan AI/runs/games").glob("*.json"))
        for path in saved:
            json.loads(path.read_text(encoding="utf-8"))
        text = "".join(path.read_text(encoding="utf-8", errors="replace")
                       for path in (log, profile / "Catan AI/runs/desktop/app.log") if path.exists())
        # Windows reports a browser that closes its connection abruptly. The game is unaffected.
        traces = [part[:2000] for part in text.split("Traceback")[1:]
                  if not ("_call_connection_lost" in part[:600] and "WinError 10054" in part[:600])]
        print(f"app alive={alive} saved games={len(saved)} tracebacks={len(traces)}")
        for part in traces[:3]:
            print("Traceback" + part)
        return int(bool(failed or traces or not alive or len(saved) != len(MODES)))


if __name__ == "__main__":
    raise SystemExit(main())
