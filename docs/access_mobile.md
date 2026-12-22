# Accessible play and phone controls

From the project root, use the [project environment](ui.md) and Node 24.

```powershell
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server --open
```

## Playing

Press **?** for the keyboard sheet. Tab and Shift+Tab move between controls. The island has one tab stop when a placement is available. Arrow keys follow nearby legal sites. Page Up and Page Down cycle every site. Home and End jump to the ends. Press Enter or Space to play. Escape cancels a build or closes an optional dialog. Required discards and trade replies need a choice.

On a phone, tap a site or use the arrows below the island. Read the selection and tap the gold button to confirm. Pinch to zoom up to 4×, drag to pan and tap **Fit board** to reset. Page zoom remains available outside the board. At the fitted scale adjacent spots can be closer than 44 pixels. Overlapping tap areas select the nearest centre, and the separate 44-pixel controls let you reach every option.

Open **Hand** for resources and development cards, **Build** for costs and purchases, **Trade** for exchanges and **Game log** for recent history. **Coach** opens a sheet that leaves the board interactive. **Settings** saves colour vision, high contrast and text size locally. Colour-blind safe mode pairs the alternative player palette with resource symbols on tiles.

The polite live region follows public playback revisions. Bot turns are batched until the turn changes or someone needs to act. Paused single steps announce immediately. Awards come from changes in public holders. Steals reveal counts only. During a modal, announcements go inside the dialog. The recap slider reads the move and each player's estimate or score. The existing server protocol supplies all required data.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -q --import-mode=importlib
.venv\Scripts\python.exe packaging/build.py --dry-run
$env:ACCESS_MOBILE_REVIEW = "1"
.venv\Scripts\python.exe -m pytest -q tests/access_mobile
```

Importlib mode avoids duplicate test module names. The focused tests use a private loopback server, isolated saved games and Playwright Chromium. Browser tests skip if Chromium is missing. Install it with `.venv\Scripts\python.exe -m playwright install chromium` if needed. The review variable refreshes the screenshots. Axe-core 4.14.1 is a web development dependency only.

### Standard

| Screen | 1440 × 900 | 768 × 1024 | 390 × 844 | 360 × 740 |
| --- | --- | --- | --- | --- |
| Lobby | [View](img/access_mobile/lobby-1440.jpg) | [View](img/access_mobile/lobby-768.jpg) | [View](img/access_mobile/lobby-390.jpg) | [View](img/access_mobile/lobby-360.jpg) |
| Game | [View](img/access_mobile/game-1440.jpg) | [View](img/access_mobile/game-768.jpg) | [View](img/access_mobile/game-390.jpg) | [View](img/access_mobile/game-360.jpg) |
| Trade | [View](img/access_mobile/trade-1440.jpg) | [View](img/access_mobile/trade-768.jpg) | [View](img/access_mobile/trade-390.jpg) | [View](img/access_mobile/trade-360.jpg) |
| Recap | [View](img/access_mobile/recap-1440.jpg) | [View](img/access_mobile/recap-768.jpg) | [View](img/access_mobile/recap-390.jpg) | [View](img/access_mobile/recap-360.jpg) |

### High contrast, colour-blind safe and 130% text

| Screen | 1440 × 900 | 768 × 1024 | 390 × 844 | 360 × 740 |
| --- | --- | --- | --- | --- |
| Lobby | [View](img/access_mobile/lobby-contrast-1440.jpg) | [View](img/access_mobile/lobby-contrast-768.jpg) | [View](img/access_mobile/lobby-contrast-390.jpg) | [View](img/access_mobile/lobby-contrast-360.jpg) |
| Game | [View](img/access_mobile/game-contrast-1440.jpg) | [View](img/access_mobile/game-contrast-768.jpg) | [View](img/access_mobile/game-contrast-390.jpg) | [View](img/access_mobile/game-contrast-360.jpg) |
| Trade | [View](img/access_mobile/trade-contrast-1440.jpg) | [View](img/access_mobile/trade-contrast-768.jpg) | [View](img/access_mobile/trade-contrast-390.jpg) | [View](img/access_mobile/trade-contrast-360.jpg) |
| Recap | [View](img/access_mobile/recap-contrast-1440.jpg) | [View](img/access_mobile/recap-contrast-768.jpg) | [View](img/access_mobile/recap-contrast-390.jpg) | [View](img/access_mobile/recap-contrast-360.jpg) |

| Phone | 390 × 844 | 360 × 740 |
| --- | --- | --- |
| Opening | [View](img/access_mobile/opening-390.jpg) | [View](img/access_mobile/opening-360.jpg) |
| Coach | [View](img/access_mobile/coach-390.jpg) | [View](img/access_mobile/coach-360.jpg) |
| Hand | [View](img/access_mobile/hand-390.jpg) | [View](img/access_mobile/hand-360.jpg) |

Chromium reported no console errors. Axe found no serious or critical violations or WCAG AA text contrast failures on the four audited screens in either configuration. Automated tests cannot verify the spoken experience or every colour combination in SVG artwork. Physical phones and assistive technology have not been tested.

### Portable bundle

| Built assets in bytes before compression | Before | After |
| --- | ---: | ---: |
| Main JavaScript | 307,320 | 316,253 |
| Main CSS | 36,567 | 43,652 |
| All JavaScript and CSS including bridge | 356,858 | 372,876 |

Growth was 4.49%. Fonts and static artwork are unchanged. The packaging dry run listed the new hashed assets in `web/dist`.
