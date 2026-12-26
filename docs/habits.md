# Your habits

Build with `npm.cmd --prefix web run build`, then run `.venv\Scripts\python.exe -m catan.server` and open [the lobby](http://127.0.0.1:8000/). Finish a four-seat solo game with a working Hard model available and let **Your decisions** finish in the recap. Open **Profile → Your habits** in the same browser.

## What counts

- **Three games per habit.** Look at the latest 20 completed reviews in order of completion, or all reviews if fewer. Add the listed losses for each kind within each game. Count a kind only if it appears in at least three different games. Average across the entire window, including zero for games without a listed loss of that kind. Multiply by 100 for estimated percentage points per game, largest first. Below three reviews the profile shows how many more are needed.
- **A change above the noise.** Compare equal early and late halves of those per-game totals. Leave the middle game out of the comparison for an odd window. Require at least three games in each half. The absolute difference between means must exceed three standard errors, with a small floating-point tolerance of 1e−12 in probability units. The standard error is `sqrt((sample_variance_early + sample_variance_late) / games_per_half)`. A lower mean in the second half indicates improvement. A higher one indicates worsening. Otherwise show **No clear trend**.

These estimates use only the [review’s rechecked decisions](game_review.md), at most five per game. For example, two listed road losses of 6 and 9 points in one game contribute 15 points and one occurrence. This measures the sum of flagged estimates. It cannot tell you how often a different move would have changed the winner. Model bias and changes in opponent strength can affect the comparison.

Setup placements count as opening. Other decisions use the played action. Choosing to roll when a card could have been played counts as card timing. Select a row to practice opening placement, longest road, robber and steal, bank and ports, or build or buy (settlements, cities and development cards). Player trades, discards and ending a turn early open their corresponding **How to play** paragraphs.

## Storage and control

The server atomically replaces `runs/games/review-habits.json` beside history, or the same filename in the configured games directory. Each record contains the UTC review date, strongest actual opponent level, counts compared and matched, and the kind and fresh loss for each listed decision. A fingerprint of the random solo seat token prevents duplicates across restarts. A separate fingerprint of a random browser cookie identifies the owner. No credentials, game codes, board, seed, hands, cards, move details or explanations are stored in this file.

Only finished reviews with one local human and no invited seats count. Hot-seat, online, spectator, imported, cancelled and unavailable reviews add nothing. An empty list of mistakes still counts as a completed review. The server skips malformed entries. If the entire file is unreadable as JSON, the profile starts empty and the next successful review starts a new file.

The shared profile, game messages, replays and exports contain no habit records. `GET /api/profile/habits` returns just the requesting browser’s summary with caching disabled. **Delete habit records** asks for confirmation before `DELETE /api/profile/habits` removes all that browser’s records, including those older than 20. Ratings, puzzle progress, replays and other browsers’ records remain.

The HttpOnly, SameSite Strict cookie lasts up to 400 days and renews on use. People sharing a browser profile also share access. Clearing the cookie loses access to the old records without erasing the file. Delete the records first if you want them removed. Keep the games directory private on disk.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/habits
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
$env:PYTHONPATH = (Get-Location).Path
.venv\Scripts\python.exe tests/habits/review_habits_ui.py
```

The 11 focused tests passed in 1.75 seconds. The default suite passed 571 tests with six skips and one Starlette TestClient deprecation warning in 777.69 seconds. Two existing keyboard-game cases timed out during setup on the first run. All three sizes passed in isolation and the full rerun passed with unchanged pytest options. Both runs used one thread per math library and a writable temporary directory under `web/.review/`.

Rebuilt `web/dist`. The Playwright script starts a loopback server with temporary history and synthetic reviews. Inspected the empty, two-game and 20-game states at 1440 × 900, 768 × 1024 and 390 × 844. Chromium reported no console errors, horizontal overflow or axe-core WCAG 2.0/2.1 A/AA and 2.2 AA violations in those nine views. Keyboard checks exercised puzzle practice and return, guide focus restoration, cancellation and confirmed deletion.

[Empty on phone](img/habits/0-390.jpg) · [Two games on tablet](img/habits/2-768.jpg) · [20 games on desktop](img/habits/20-1440.jpg) · [20 games on phone](img/habits/20-390.jpg)

Unverified with physical phones, screen readers, other browsers, packaged executables and multiple server processes sharing a file. The habits checks use synthetic decisions and did not run long simulations.
