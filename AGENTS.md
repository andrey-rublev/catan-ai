# catan-ai — agent conventions

An original Catan-style board game engine plus an AI that learns to play it via self-play.
Several agents may work in this repo at the same time, each on its own directories.

## Rules for every agent
- Python is NOT on PATH in your sandbox. Always use the repo venv: `.venv\Scripts\python.exe`
  (e.g. `.venv\Scripts\python.exe -m pytest -q`, `.venv\Scripts\python.exe -m pip install <pkg>`).
  Record every dependency you install in `pyproject.toml`.
- Python 3.11+, type hints, `pyproject.toml` at repo root (package name `catan`, src layout not required).
- Tests use `pytest` and live in `tests/`. Run `.venv\Scripts\python.exe -m pytest -q` before you finish; all tests must pass.
- Only edit files inside the directories your task brief assigns you, plus adding deps to `pyproject.toml`.
- Do NOT run `git commit`, `git push`, or rewrite history. The orchestrator commits: each large change lands as about 3 focused commits, then is pushed to `origin`.
- Do not reproduce the official Catan board art, branding or rulebook text; implement the standard
  base-game mechanics in your own code and words.
- Keep it fast: the engine is used for millions of self-play games. Avoid per-step deep copies where a
  cheaper clone works; prefer integer ids and numpy arrays.
- When done, write a short `docs/<your-task-name>.md` describing what you built, how to run it, and
  anything left undone. End your final message with a one-paragraph summary.

## Layout
- `catan/engine/`  — rules, board, state, legal actions (task: engine)
- `catan/bots/`    — random + heuristic bots (task: bots)
- `catan/rl/`      — encoding, network, self-play, training (task: rl)
- `web/`           — browser UI to watch/play against bots (task: ui)
- `tools/`         — orchestration scripts (do not edit)
