# Tidehold coach and game history

Run from the project root with the repository virtual environment. Use the RL extra for neural play and analysis.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[rl,test]"
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server
```

Open [Tidehold](http://localhost:8000). Choose **Meet the bots** for the difficulty ladder and five personalities. **Player trading** controls offers between players. Bank and harbor exchanges remain available.

## Learn while playing

Turn on **Coach** during a human game. Select a numbered suggestion to read its reason and locate it on the board. Make the move with the usual game controls. The seat token and revision go to `POST /api/games/{code}/coach`. Only the current human seat can request analysis. A worker receives that seat’s immutable public view and legal IDs. Moves can proceed while analysis runs. Both ends discard stale replies.

Hard uses the newest readable `checkpoints/**/best.pt` by default, including its search settings. An explicit lobby model overrides that selection. The first suggestion follows the room’s Hard policy. The coach compares that move and leading policy alternatives on four paired simulations sampled independently of the real game from the acting seat’s view. It uses terminal outcomes or the value net at the next building opportunity, with a 36-action limit. The percentages are estimates. Hard’s own deeper search and tactical rules can favor a different move from the highest short simulation estimate.

## Review a game

Finished games save automatically in `runs/games/`. Results show each seat’s independent value estimate before every move and the actual outcome at the end. The estimates need not sum to 100%. Select a player to isolate their line. Use the slider to inspect individual moves. **Key moments** opens the three largest changes at distinct moves, measured in percentage points. With two or three seats or no usable checkpoint, Medium gives advice and results show visible victory points with final scores.

**History** lists finished games. Step through a replay with the arrow buttons, or focus the slider and use arrow keys, Home and End. The log includes the move just played. The coach reviews the next decision. To keep hands private, replay comparisons include publicly available actions and placements of the type actually bought. Single public choices get an explanation. Discards stay private. Analysis finishes in the background. Export waits for it.

`GET /api/history` lists games, `GET /api/history/{id}` returns the board and steps, and `GET /api/history/{id}/export` downloads JSON. Import posts a validated replay to `/api/history/import` under a new ID. These are read-only public snapshots with the map seed, separate from trusted restart saves. They exclude hands, decks, random streams, seat tokens and invitation keys. Keep the server local. Anyone with server access can view the public archive. Use a separate directory for `TIDEHOLD_SAVES`.

## Verification

Build first. Run `.venv\Scripts\python.exe -m pytest -q tests/coach_ui` for public-view isolation, legality, nonblocking requests, game completion, export/import, replay and headless Chromium. Run `.venv\Scripts\python.exe -m pytest -q` for all tests. See [UI polish](ui_polish.md) for local Chromium cache setup.

| Playwright review | 1440 × 900 | 768 × 1024 | 390 × 844 |
| --- | --- | --- | --- |
| Lobby | [Before](img/coach_ui/before-lobby-1440.png) / [After](img/coach_ui/after-lobby-1440.png) | [Before](img/coach_ui/before-lobby-768.png) / [After](img/coach_ui/after-lobby-768.png) | [Before](img/coach_ui/before-lobby-390.png) / [After](img/coach_ui/after-lobby-390.png) |
| Opening | [Before](img/coach_ui/before-opening-1440.png) / [After](img/coach_ui/after-opening-1440.png) | [Before](img/coach_ui/before-opening-768.png) / [After](img/coach_ui/after-opening-768.png) | [Before](img/coach_ui/before-opening-390.png) / [After](img/coach_ui/after-opening-390.png) |
| Result | [After](img/coach_ui/after-result-1440.png) | [After](img/coach_ui/after-result-768.png) | [After](img/coach_ui/after-result-390.png) |
| Replay | [After](img/coach_ui/after-replay-1440.png) | [After](img/coach_ui/after-replay-768.png) | [After](img/coach_ui/after-replay-390.png) |

A local check used board seed 1729, simulation seed 42, one Hard player and three Medium players with trading on. A separate worker analyzed the same decisions concurrently. All 89 first picks matched Hard. Hard’s move selection averaged 16.3 ms, p95 was 61.7 ms and the slowest call took 456.6 ms. This single game excludes model load, network and playback delays.

Playwright completed a game, downloaded and imported a replay, and navigated by key moment and slider with no console errors. Automated axe checks for WCAG 2.0 and 2.1 A and AA rules found no violations on the lobby, active coach, history and replay screens at 1440 and 390 pixels. Screenshots use full page height and reduced motion. Hardware phone and screen-reader testing remain unverified.
