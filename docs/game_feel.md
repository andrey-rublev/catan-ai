# Tidehold turn playback and game recap

Run these commands at the repository root after [installing Tidehold](ui.md).

```powershell
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server --open
```

In **Settings**, choose **Full**, **Quick** or **Off**. Full is the default. A device preference for reduced motion selects Off until you choose a speed. Earlier Subtle preferences use Quick timing. Sound effects start off. After enabling them, use the volume slider and play a move. Web Audio synthesizes every cue locally after a user gesture.

**Watch AI** lets you step through moves or change the AI delay independently. The browser plays new revisions in order. Bot animations use up to 1.6 seconds per turn on Full and 540 ms on Quick, with shorter durations at fast playback speeds. Off applies incoming frames immediately. Changing motion or hiding the tab clears pending animations. The Web Animations API changes only transforms and opacity. Cards fly to the player list on desktop and the colored dice-result badges on narrow screens.

## Public data and recap

Each WebSocket frame adds an ordered `events` array for its `rev`. The first frame after connecting is a snapshot. Repeated revision numbers can update playback controls without repeating effects. Dice precede production, robber moves precede steals, and completed trades list both public bundles. A null partner means the bank. Stolen cards travel face down.

New `GET /api/history/{id}` responses include an optional `recap`. Each player's VP row counts points contributed by settlements, cities, development cards and both awards. Earned cards count actual payouts from rolls, excluding setup grants, trades, steals and development cards. Histogram bins run from 2 through 12. The expected count for total n is rolls × (6 − |7 − n|) / 36.

**Game recap** opens at the end. Press Escape to return to **View game recap**. Select a key moment or award to replay the move. Key moments rank the largest absolute change at three distinct moves, including setup. The existing coach supplies win estimates with a compatible four-seat model. Other tables show VP changes. Older archives remain readable and do not gain missing production data retroactively.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -q --import-mode=importlib
.venv\Scripts\python.exe packaging/build.py --dry-run
$env:GAME_FEEL_REVIEW = "1"
.venv\Scripts\python.exe -m pytest -q tests/game_feel
```

The suite uses importlib mode to handle duplicate test filenames. The browser tests use Chromium and skip if it is missing. They check a switch from Full to Quick between a roll and a build, keyboard focus, audio activation after a gesture, and playback through the recap on Quick and Off. The optional review captures a production animation partway through a real roll and plays the game to completion. If `web/.review/play-axe.js` is available, it checks the recap against WCAG 2.0 and 2.1 A and AA rules.

| Chromium viewport | Production | Card transfers | Recap |
| --- | --- | --- | --- |
| 1440 × 900 | [View](img/game_feel/production-1440.jpg) | [Bank trade](img/game_feel/bank-1440.jpg) | [View](img/game_feel/recap-1440.jpg) |
| 768 × 1024 | [View](img/game_feel/production-768.jpg) | [Player trade](img/game_feel/trade-768.jpg) | [View](img/game_feel/recap-768.jpg) |
| 390 × 844 | [View](img/game_feel/production-390.jpg) | [Steal](img/game_feel/steal-390.jpg) | [Scores](img/game_feel/recap-390.jpg) · [Analysis](img/game_feel/recap-analysis-390.jpg) |

[Phone settings](img/game_feel/settings-390.jpg)

| Production assets, bytes before compression | Before | After |
| --- | ---: | ---: |
| Main JavaScript | 298,083 | 307,320 |
| Main CSS | 34,441 | 36,567 |
| All JS and CSS including the bridge | 345,495 | 356,858 |

A Chromium headless sample recorded 42 to 43 animation-frame intervals during a card transfer at each viewport. The median was 16.7 ms and p95 was 16.8 ms at all three sizes. This sample measures browser callback timing. No temporary cards remained after playback.

Fonts and static artwork are unchanged. No additional runtime dependency or audio file is required. Hardware frame rates, physical audio output and screen reader behavior have not been verified.
