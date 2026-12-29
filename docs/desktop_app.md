# Catan AI as a desktop app

A window of its own on this computer, with no terminal, tabs or address bar, made the same way as the geoguessr-AI app.

```powershell
.venv\Scripts\python.exe -m catan.desktop --shortcut   # once: icons on the desktop and in the Start menu
.venv\Scripts\python.exe -m catan.desktop              # or open it from here
```

- **How it works:** `catan/desktop.py` serves the page to this computer only (127.0.0.1) and Edge, or Chrome, shows it with `--app`. It needs nothing installed besides the repository and its `.venv`, and it plays the models in `checkpoints/`, so a newly installed Hard is there at the next start.
- **Closing the window** stops the server about three to five seconds later. Unfinished games stay in `runs/saves`.
- **Opening it again** brings the open window forward. If a server already runs on port 8000 (`python -m catan.server`), the window opens on that one and leaves it running.
- **Its own profile:** the window keeps its settings and its seats in unfinished games in `runs/desktop/window`, apart from the normal browser. A game that was started in a normal browser is therefore continued there.
- **Animations** always start on, even if Windows has its animation effects switched off, as on the PC. That switch used to hide every move. Settings in the app still turns them off.
- **Ports:** 8000, or 8123 or 8124 if another program has it. The browser keeps settings per port, so they are fixed.
- **Problems** show a message and are written to `runs/desktop/app.log`.
- It uses the web page that is already built in `web/dist`. After changing `web/`, build it as in [the UI guide](ui.md).

The app for someone without Python is a different one: [Catan AI for Windows](portable_app.md).

Checked on the PC on 2026-12-28 through the desktop icon: the window was there in about 2 seconds (5 the first time), a second start and a fast double start gave one window, and the server stopped after the window was gone. Tests: `tests/desktop_app`.
