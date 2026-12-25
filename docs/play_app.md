# Play Tidehold locally

From the repository root, with the [project environment](ui.md) and Node 24 installed, run

```powershell
.venv\Scripts\python.exe -m catan.server --open
```

The launcher runs npm ci if the build tools are missing, rebuilds a missing or outdated web bundle, then opens [the local table](http://127.0.0.1:8000/) once the server is listening. Keep the terminal open. Ctrl+C stops the server. Without `--open`, the server uses the existing bundle and leaves the browser alone. For restart recovery, set `TIDEHOLD_SAVES` to a private directory separate from the public archive before launching.

## First game

Select **Guided game**, choose your opponents and press **Start game**. Follow the highlighted board sites, tiles and controls. The first placements and roll advance the guide. Use **Next** or the back arrow at any time. **Skip tutorial** keeps your place. The book button opens **How to play** with resume, restart, costs, scoring and keyboard controls. Trade and card choice dialogs also have a compact reference. Use Tab to reach the board, arrows to move and Enter or Space to play.

**Hot-seat** starts with two local humans. Set two to four seats, choose **Local human** for each extra person and select bots for any remaining seats. Hard and Expert require four seats and a compatible local checkpoint. The roster identifies fallbacks. A pass screen asks the next human to reveal their hand, including after a reload or when responding to a trade. Only public board information stays visible during bot moves. The shared browser holds all local tokens. Use [separate invitations](ui.md) for players who need separate access.

The lobby reopens with the players, colors and rules of the last game started in this browser, on a new island. After a game, **Play again** opens the same table on a new island and **Same island** keeps the board but deals new dice and cards. **Change setup** returns to the lobby. Friends need a new invitation. Guests, and games saved before this existed, only get **Play again**, which opens the lobby.

**Settings** saves the AI pause, animation level, synthesized sounds, palette and end-turn warning in this browser. Reduced motion overrides animations. Sounds and warnings start off. Local players can change speed midgame. The server keeps its short pause for trade replies. Coach, [History and replays](coach_ui.md) use their existing controls and file formats.

## Local profile

**Profile** reads `GET /api/profile` on demand. It counts finished games in `runs/games/` with exactly one human, including imported results. Duplicate copies with the same date, seed, seats and scores count once. Everyone using this server shares the profile. The strongest actual opponent determines difficulty, with specialists rated Medium. Results use final VP including hidden points. A draw counts as a game and breaks a streak without moving the rating.

| Level | Win | Loss |
| --- | ---: | ---: |
| Easy | +8 | −24 |
| Medium | +16 | −16 |
| Hard | +24 | −8 |
| Expert | +28 | −8 |

The initial rating is 1,000. No account, separate stats database or network service is required.

## Verification

Build before testing. Run `.venv\Scripts\python.exe -m pytest -q --import-mode=importlib` to accommodate duplicate test filenames or append `tests/play_app` for focused checks. The launch test replaces the OS browser call and checks the live page. The headless Chromium test uses a temporary archive and covers settings, keyboard play, tutorial progress, privacy, an AI between local players, and an end-turn confirmation. To refresh the screenshots, set `$env:PLAY_APP_REVIEW = "1"` and run the focused tests. Set `PLAY_APP_AXE` to a local axe-core script to print accessibility findings. Physical device and screen reader testing remain unverified.

Chromium and axe-core 4.10.3 reported no console errors or automated WCAG A/AA violations on the six screens below. In one local game with board seed 1729, simulation seed 42, trading enabled and single-threaded BLAS, the default Hard policy with search made 98 decisions. Its p95 was 27.4 ms and its slowest choice took 760.5 ms. Three Medium opponents made 346 decisions with a p95 of 0.31 ms. This sample times policy selection only, excluding model load, network and intentional pauses.

| Playwright | 1440 × 900 | 768 × 1024 | 390 × 844 |
| --- | --- | --- | --- |
| Lobby | [View](img/play_app/lobby-1440.jpg) | [View](img/play_app/lobby-768.jpg) | [View](img/play_app/lobby-390.jpg) |
| Tutorial | [View](img/play_app/tutorial-1440.jpg) | [View](img/play_app/tutorial-768.jpg) | [View](img/play_app/tutorial-390.jpg) |
| Pass | [View](img/play_app/pass-1440.jpg) | [View](img/play_app/pass-768.jpg) | [View](img/play_app/pass-390.jpg) |
| Turn | [View](img/play_app/turn-1440.jpg) | [View](img/play_app/turn-768.jpg) | [View](img/play_app/turn-390.jpg) |
| Settings | [View](img/play_app/settings-1440.jpg) | [View](img/play_app/settings-768.jpg) | [View](img/play_app/settings-390.jpg) |
| Profile | [View](img/play_app/profile-1440.jpg) | [View](img/play_app/profile-768.jpg) | [View](img/play_app/profile-390.jpg) |
