# Contributing

Thanks for helping. Bug reports, games where the AI did something silly, and pull requests are all welcome. Issues marked [good first issue](https://github.com/andrey-rublev/catan-ai/labels/good%20first%20issue) are a good place to start, and [Discussions](https://github.com/andrey-rublev/catan-ai/discussions) is the place for questions and ideas.

## Three rules

- **Our own work.** The rules engine, artwork and wording are this project's own. Don't add the official game's art, branding or rulebook text.
- **Fair AIs.** An AI only knows what a player in its seat could know: never another hand, the deck's order or the next roll.
- **Stronger means measured.** A change to how Hard or Expert plays needs a match on boards neither version has seen, with the rule for passing written down before the first game. See [the release gate](docs/release_gate.md).

## Set up

On Windows 10 or 11, with Python 3.11 or newer and Node 24:

```powershell
git clone https://github.com/andrey-rublev/catan-ai
cd catan-ai
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test]"
.venv\Scripts\python.exe -m catan.get_model
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.desktop
```

With Visual Studio's C++ tools, `.venv\Scripts\python.exe -m catan.rl.native` compiles the part that lets Hard think in time and Expert search for trades.

## Before a pull request

```powershell
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe -m pytest -q
```

GitHub runs the same tests on Windows for every pull request.

- Keep a pull request to one change, and say in it what you saw before and after. For the app, add a picture.
- Add a test for a fix, so it stays fixed.
- Write like the code around it: plain words, and comments that say why rather than what.
- The engine plays millions of games in training, so keep it fast.

`runs/`, `checkpoints/` and `data/` hold games, networks and training data. Git ignores them: don't commit them.

## Releases

Set `version` in `pyproject.toml` and write `installer/release-notes.md` first. A tag like `v1.1.0`, which must match, builds `Catan-AI-Setup.exe`, installs it on a clean GitHub computer, plays whole games with it there, and publishes the release only if that works. The networks are released separately, and `catan/get_model.py` names the current ones with their SHA-256.
