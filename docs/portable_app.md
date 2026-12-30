# Catan AI for Windows

## Give someone the game

Send them [Catan-AI-Setup.exe](https://github.com/andrey-rublev/catan-ai/releases/latest/download/Catan-AI-Setup.exe). It needs no administrator, Python, torch, Node, account or internet connection, and puts Catan AI in the Start menu and, if they like, on the desktop. The app opens [in a window of its own](desktop_app.md) with Edge or Chrome, and closing the window ends it. It serves the page to that computer only.

Settings, unfinished games and finished games stay under `%LOCALAPPDATA%\Catan AI\runs`, also after an update or when the app is uninstalled. A computer that has the older `%LOCALAPPDATA%\Tidehold` folder goes on using that one. The separate online bridge is not in the Windows app. `Catan AI.exe --no-browser` only starts the server, on port 8000.

## Release

1. Set `version` in `pyproject.toml` and write `installer/release-notes.md`.
2. If Hard is a new model, release its `hard.npz` and `hard.json` as `hard-NAME`, and put the name and the SHA-256 of both in `catan/get_model.py`.
3. Push to a branch that starts with `release-`. GitHub builds the installer (`.github/workflows/setup.yml`), installs it on a clean computer, plays a whole game between Hard and Expert there, three more by mouse, touch and keyboard, and uninstalls it. The installer is kept with the run.
4. Merge, then push a tag like `v1.0.0`. The same steps run again, and the release is published only if all of them pass.

[The live demo](https://andrey-rublev.github.io/catan-ai/) is the app's own page replaying a recorded game. `scripts/build_demo.py` builds it, and `.github/workflows/demo.yml` publishes it when the page changes.

## Build or export

On Windows x64, start at the repo root with Node 24 and the repo venv. `python -m catan.get_model` downloads the first model in `HARD_ORDER`. If its `best.pt` is there instead, the build exports it, which needs the RL extras.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[package,test]"
.venv\Scripts\python.exe -m catan.get_model
.venv\Scripts\python.exe packaging/build.py --dry-run
.venv\Scripts\python.exe packaging/build.py
```

The dry run shows the entry point, exclusions, fixed files and any compiled assets currently in `web/dist/assets`. A real build installs the locked web dependencies, runs Vite, exports the model and creates a PyInstaller one-folder distribution. On rebuild, PyInstaller may ask before replacing its output directory. To use just the model with an existing server, run the following on the build machine and copy both `hard.npz` and `hard.json` into `checkpoints/v3a-combined/` on the target.

```powershell
.venv\Scripts\python.exe -m catan.rl.portable
```

The JSON includes the source and weight SHA-256 hashes and full search settings. NumPy inference uses the existing search and trade adapters. PyYAML is a base dependency because the shared rollout module imports the configuration reader. Four-seat automatic Hard tries the newest readable best.pt with PyTorch, then the portable export, then Medium. Players shows the active backend and search status. Invalid explicit checkpoint paths and smaller tables retain the Medium fallback.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe packaging/review.py
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:TIDEHOLD_BENCHMARK = "1"
.venv\Scripts\python.exe -m pytest -q -s tests/portable_app
```

To play whole games against a build, run the command below with port 8000 free. It copies the app to a path with a space, hides Python, starts from an empty profile and plays three games at once by mouse, touch and keyboard. It takes about a minute. Add `--level expert` to play against Expert instead of Hard.

```powershell
.venv\Scripts\python.exe packaging/play_check.py
```

On 2026-12-27 it was built with **Your mistakes** (`runs/release-2026-12-27-mistakes`) and passed all six whole games, three against Hard and three against Expert.

Earlier that day it was built again with the reworded bot guide (`runs/release-2026-12-27`, 75.8 MiB) and passed all six whole games.

On 2026-12-26 the v11a-offers build (75.8 MiB, `runs/release-2026-12-26-adaptive-r2`) started in 1.7 seconds and passed all six whole games, three against Hard and three against Expert. A first try was 430 MiB, because PyInstaller also packed the table mode's camera and Whisper packages once they were installed in the venv. The build leaves out their model files, so `packaging/build.py` now excludes the packages, and a table in the Windows app has no camera. It does include the script for Windows speech recognition, which was missing before; that has not been tried with a microphone.

Earlier that day the build whose Expert [searches for its own trade offers](offers.md) (75.3 MiB, `runs/release-2026-12-26-offers`) passed all six whole games, three against Expert and three against Hard.

Earlier that day the v11a-both build (75.2 MiB, `runs/release-2026-12-26-both`), with the compiled library and **Your habits**, passed all six whole games, three against Hard and three against Expert, with all games saved and no tracebacks.

On 2026-12-25 the build with [Expert](deep_turns.md) (75.1 MiB) started in about 1.7 seconds and passed 23 of 24 whole games, all 15 against Expert. In the other, a keyboard game against Hard, the server refused an out-of-date key press.

The likely cause was found later that day: a second press before the server's answer sent the same move again, and the page showed "Move unavailable". The page now sends one move per position and accepts a new try after a refusal or a lost connection (`tests/double_move/`). The rebuilt app started in 1.3 and 1.7 seconds and passed all six whole games, three against Expert and three against Hard.

Earlier that day the v11a-turns build (75.1 MiB, because it holds two networks) started in 1.3 seconds and finished all three games with no page errors or tracebacks. Earlier that day a v7a-turns build with **Play again** and **Same island** started in 1.8 seconds and finished all three games with no page errors or tracebacks and all three games saved. That run used the build machine, so a second PC remains unverified.

The full suite passed all 315 tests. The parity test uses trading, three heuristic opponents and one rotating Hard seat on seeds 1729 through 1734. All 453 non-forced choices matched. The optional wall-clock check enforces p95 below 50 ms on an idle machine. An initial run measured 30.8 ms p95. With six background Python workers active, four normal-priority runs missed the target at 50.19, 53.02, 50.86 and 52.41 ms. Below-normal priority under load took 69.8-87.1 ms and pinning to one busy core took 119.2 ms. Search settings were identical throughout. Timing includes only move selection. The longest initial decision took 517 ms.

On this Windows x64 host, PyInstaller 6.22.3 produced a 69,948,730-byte folder (66.7 MiB). The first process launch through the first successful HTTP response took 3.38 seconds, excluding browser startup. A restart took 1.69 seconds. The review uses a temporary user profile and `--no-browser` to drive the packaged server through Playwright. Chromium reported no installability or console errors. The check played a setup pair against portable Hard, stopped the process, reloaded offline and retried by keyboard after restart. Physical devices, OS-level shortcut installation and other browsers remain unverified.

| Screen | 1440 x 900 | 768 x 1024 | 390 x 844 |
| --- | --- | --- | --- |
| Lobby | [View](img/portable_app/lobby-1440.jpg) | [View](img/portable_app/lobby-768.jpg) | [View](img/portable_app/lobby-390.jpg) |
| Players | [View](img/portable_app/players-1440.jpg) | [View](img/portable_app/players-768.jpg) | [View](img/portable_app/players-390.jpg) |
| Offline | [View](img/portable_app/offline-1440.jpg) | [View](img/portable_app/offline-768.jpg) | [View](img/portable_app/offline-390.jpg) |
