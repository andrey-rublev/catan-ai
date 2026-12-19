# Tidehold UI polish

## Play locally

From the repository root in PowerShell, use the project virtual environment and Node 24.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server
```

Open [Tidehold](http://localhost:8000). For Hard, install the RL extra as described in [the original UI guide](ui.md) and use four seats. Easy chooses random moves. Medium uses a strategy bot. Hard uses a trained model with search when the checkpoint supports it. The roster identifies models without search and any fallback to Medium. The only new server data is a per-seat flag for active search.

## Review and changes

| Issue in the original game | Change |
| --- | --- |
| The 390px lobby pushed Start game below the fold. The table grew to 1,766px after a roll. On tablet the island competed with the sidebar. | A compact preview and controls fit the default phone lobby. The board, hand and build costs stay together. Players, game log and bank open from the bar under the board on smaller screens. The captured 390×844 turn fits one screen. Additional cards and smaller displays can still scroll. |
| Setup gave no round number. Bots showed the same instructions as the active human, with 1.1 seconds between actions. | The banner gives the actor, setup round or turn, and next move. Thinking, remote waits and paused playback are distinct. Human games request 550 ms between bot moves. Spectator speed remains adjustable. |
| Faint disabled controls, small resource icons and repeated cost symbols made the hand hard to compare. Roll gains relied on color. | Larger counts, matching symbols, quantity labels, higher contrast and initials identify resources and gains. Y indicates your seat. A highlighted roll shows matching unblocked tiles. |
| Each opening corner required its own Tab stop. Road targets were small. The robber jumped between tiles. | One Tab stop enters the board. Arrows move spatially, Page Up and Page Down cycle options, and Home and End jump to the extremes. Enter or Space picks a site. Escape cancels a build. Larger hit areas and focus outlines accompany spoken descriptions. Dice, pieces and the robber use short transform animations disabled by reduced motion. |
| The log used seat numbers and the results confused city points with city counts. | The newest moves appear first with player names. Final standings separate actual buildings, road length, knights, card points and awards. View board closes the results and View final scores reopens them. |

## Screenshots

Two complete games on board seed 1729 used one human seat and three Medium bots. Playwright resized the same position for each checkpoint and accelerated bot delays for capture. The board seed fixes terrain only, so rolls, positions and scores can differ between games. The PNGs use 75% of the viewport pixel dimensions and an indexed palette. Full-page captures show the original scrolling distance.

| Stage | 1440×900 | 768×1024 | 390×844 |
| --- | --- | --- | --- |
| Lobby | [before](img/ui_polish/before-lobby-1440.png) / [after](img/ui_polish/after-lobby-1440.png) | [before](img/ui_polish/before-lobby-768.png) / [after](img/ui_polish/after-lobby-768.png) | [before](img/ui_polish/before-lobby-390.png) / [after](img/ui_polish/after-lobby-390.png) |
| Opening | [before](img/ui_polish/before-opening-1440.png) / [after](img/ui_polish/after-opening-1440.png) | [before](img/ui_polish/before-opening-768.png) / [after](img/ui_polish/after-opening-768.png) | [before](img/ui_polish/before-opening-390.png) / [after](img/ui_polish/after-opening-390.png) |
| Turn | [before](img/ui_polish/before-turn-1440.png) / [after](img/ui_polish/after-turn-1440.png) | [before](img/ui_polish/before-turn-768.png) / [after](img/ui_polish/after-turn-768.png) | [before](img/ui_polish/before-turn-390.png) / [after](img/ui_polish/after-turn-390.png) |
| Final | [before](img/ui_polish/before-final-1440.png) / [after](img/ui_polish/after-final-1440.png) | [before](img/ui_polish/before-final-768.png) / [after](img/ui_polish/after-final-768.png) | [before](img/ui_polish/before-final-390.png) / [after](img/ui_polish/after-final-390.png) |

## Verify

Build the frontend first. In another PowerShell window with the server running, use the following commands. A workspace browser cache and a unique temporary directory work on Windows accounts with restricted global caches.

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = "$PWD\web\.review\browsers"
.venv\Scripts\python.exe -m playwright install chromium
$env:PYTEST_ADDOPTS = "--basetemp=web/.review/pytest-$([guid]::NewGuid().ToString('N')) -p no:cacheprovider"
.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix web run review
```

The tests under `tests/ui_polish/` start their own loopback server. They play both settlement and road pairs plus three human turns against a bot at each size. They check keyboard focus, forced actions, turn feedback, log access, browser errors and reduced motion on the phone. The separate npm review exercises sharing, invitations, playback and the end of a game. Set `$env:MODEL` to a local checkpoint path to include Hard.

The manual review used headless Chromium and automated axe checks on the lobby, opening and turn screens. Physical phone and screen-reader testing remain unverified.
