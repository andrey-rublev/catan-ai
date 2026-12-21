# Task: portable_app

Read `AGENTS.md`, `docs/play_app.md`, `docs/ui.md`, `docs/coach_ui.md` and `catan/rl/serving.py`. You own `web/`,
`catan/server/`, `packaging/` (new), `catan/rl/portable.py` (new), `tests/portable_app/` and `docs/portable_app.md`.
Another agent is editing `catan/rl/` search code in parallel. Do not edit any other file under `catan/rl/`, nor `catan/engine/`
or `catan/bots/`. Use their public APIs only. All existing tests (including `tests/play_app/` and `tests/coach_ui/`) must pass.

## Goal
Today a player needs the repo venv with torch and Node to play. Make the game easy to hand to someone else:

1. **Torch-free inference:** `catan/rl/portable.py` loads an exported `.npz` of the installed Hard AI (`v3a-combined`) and
   runs the same policy and the same search settings with numpy only. Add an export command that writes the `.npz` plus a
   small JSON manifest (settings, source checkpoint hash). Parity test: on fixed seeds, the portable player picks exactly the
   same actions as the torch serving player for at least 300 non-forced decisions, and its p95 stays under 50 ms.
2. **Server falls back cleanly:** `catan.server` uses torch when present, otherwise the portable model, otherwise the best bot
   available, and the roster says which one is in use.
3. **Portable Windows build:** a documented script under `packaging/` builds a one-folder app (PyInstaller or similar; add it
   to an optional `package` extra in `pyproject.toml`) that contains the prebuilt web bundle and the portable model, and starts
   the server and opens the browser on double-click. No torch, no Node, no network access needed at runtime. Record the folder
   size and cold-start time. Do not commit build outputs (add them to `.gitignore`).
4. **Installable web app:** a web manifest and a small service worker so the local table can be installed from the browser
   and shows a friendly offline page when the server is not running. Icons are our own simple SVG art.
5. **Quality:** Playwright review at 1440x900, 768x1024 and 390x844 of anything you change visually, screenshots in
   `docs/img/portable_app/`, no console errors, keyboard and ARIA support kept.

Tests in `tests/portable_app/` cover:
- Portable vs torch action parity on fixed seeds (skip cleanly if torch is missing).
- Server fallback order with torch hidden.
- Manifest and service worker are served with the right content types.
- The packaging script's file list (a dry-run mode), without running a full build in the test suite.
