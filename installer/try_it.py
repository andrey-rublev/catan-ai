"""What Setup installed has to play before a release goes out. GitHub runs this on a computer that has never
seen the project (see .github/workflows/setup.yml). It needs only the websockets package.

    python installer/try_it.py "C:\\...\\Programs\\Catan AI"
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import Request, urlopen

from websockets.sync.client import connect

URL = "http://127.0.0.1:8000/"


def ask(path: str, body: dict | None = None):
    request = Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as answer:
        return json.loads(answer.read())


def wait_ready(process: subprocess.Popen) -> float:
    start = monotonic()
    while monotonic() - start < 60:
        try:
            if ask("manifest.webmanifest")["short_name"] == "Catan AI":
                return monotonic() - start
        except OSError:
            if process.poll() is not None:
                raise SystemExit(f"The app ended with exit code {process.returncode}")
            sleep(.2)
    raise SystemExit("The app did not answer within a minute")


def play() -> None:
    """Four trained players, watched to the end."""
    game = ask("api/games", dict(seats=["neural", "neural", "neural", "expert"], seed=11, delay_ms=0))
    moves, start = 0, monotonic()
    with connect(URL.replace("http", "ws") + "api/games/" + game["id"], max_size=None) as socket:
        socket.send(json.dumps(dict(token=next(iter(game["tokens"])))))
        socket.send(json.dumps(dict(control="play")))  # A watched game starts paused.
        while True:
            frame = json.loads(socket.recv(timeout=60))
            assert "error" not in frame, frame
            # A missing model or library would quietly make them weaker.
            assert frame["seats"] == ["neural", "neural", "neural", "expert"], frame["seats"]
            assert frame["backends"] == ["portable"] * 4, frame["backends"]
            moves += 1
            if frame.get("scores"):
                break
    print(f"Hard and Expert played {moves} moves in {monotonic() - start:.0f} s: {frame['scores']}")


def main() -> None:
    app = Path(sys.argv[1])
    assert (app / "LICENSE.txt").exists() and (app / "Third-party licenses.txt").stat().st_size > 10_000
    environment = {**os.environ, "PATH": rf"{os.environ['SystemRoot']}\System32"}  # so that it can't find a Python

    # As someone opens it: a window of its own, on a server that ends with it.
    process = subprocess.Popen([app / "Catan AI.exe"], env=environment, cwd=os.environ["TEMP"])
    print(f"Window mode answered in {wait_ready(process):.1f} s")
    sleep(8)
    log = Path(os.environ["LOCALAPPDATA"], "Catan AI/runs/desktop/app.log")
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    assert process.poll() is None and "Traceback" not in text, text[-3000:]
    window = Path(os.environ["LOCALAPPDATA"], "Catan AI/runs/desktop/window")
    assert window.is_dir() and any(window.iterdir()), "no browser window was opened"

    play()
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    assert "Traceback" not in text, text[-3000:]
    process.terminate()
    print("All there.")


if __name__ == "__main__":
    main()
