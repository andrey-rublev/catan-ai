# Your mistakes

Finish a four-seat solo game with Hard available. Let **Your decisions** finish in the recap, then choose **Practice your mistakes**. You can also open **Puzzles → Your mistakes** in the same browser. A new position is due immediately. Only decisions listed in a [completed review](game_review.md) count, up to five per game. Games with invited players, shared seats, spectators, imported replays and incomplete reviews add nothing. Older habit summaries cannot reconstruct positions.

## Playing and scoring

The usual puzzle board, hand, trade and build controls accept the original legal moves. The board uses the puzzle seat colors. After answering, compare **Played** and **Better** with the original estimates and reason. Practice never updates daily progress, streak, solved count or rating.

- Choosing the better move counts as right. Repeating the played move counts as a miss.
- For a different move, Hard compares it with the stored better move on 20 fresh paired worlds sampled from the observation. The reveal keeps the fresh estimates separate from the original ones. A miss requires the stored alternative to lead by more than both four percentage points and three sample standard errors of the paired differences. Otherwise the answer counts as right with **No clear loss**. This does not establish optimal play.
- Without Hard, a third move displays **Not measured** and stays due without changing the schedule. The original pair still works.
- Dates follow UTC. A miss resets the run and brings the position back tomorrow. The first two consecutive right answers schedule it for 3 and then 10 days later. The third finishes it. Refreshing or answering from another tab cannot advance a position twice on the same day.

## Privacy and removal

The server stores `review-mistakes.json` in the games directory, normally `runs/games`. Each saved position contains the acting seat’s immutable observation (including its own cards, the public board, resource counts, deck size and public trade state), legal action IDs, the two reviewed action IDs and estimates, and the reason. A random position ID, browser fingerprint, next due date and consecutive right count support ownership and scheduling. No rival hands, deck order, random state, game seed, room code or credentials are stored. The question omits the answer and estimates.

The [habits](habits.md) cookie controls access. Both features use the same lock, atomic file replacement and per-record validation. The server skips malformed entries. Responses are private and uncached. The file is readable on disk, so keep the games directory private. Anyone using the same browser profile shares access. Clearing cookies loses access without deleting the file.

**Manage** removes individual positions, including finished ones, without changing habits. **Profile → Your habits → Delete habit records** clears both sets for this browser. At most 60 positions remain per browser. When space runs out, the oldest saved finished positions go first, followed by the oldest remaining positions.

## Run and verify

From the repository root with the existing Python and web dependencies installed, run the following commands and open [Catan AI](http://127.0.0.1:8000/).

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server
```

To repeat the focused checks, use a writable temporary directory and the same thread settings.

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/own_mistakes
$env:PYTHONPATH = (Get-Location).Path
$env:PLAYWRIGHT_BROWSERS_PATH = (Resolve-Path web/.review/browsers).Path
.venv\Scripts\python.exe tests/own_mistakes/review_ui.py
```

The build and all 11 focused tests passed. Swapping opponents’ resource and development hands, reversing the deck and changing the random state left the serialized position byte-for-byte identical. Tests also cover restart deduplication, access, malformed records, removal, retention, grading, scheduling and daily progress isolation.

The suite was split into three pytest groups with one math thread per library. Windows denied access to the default pytest temp folder for 208 cases. Rerunning only those cases with separate writable `--basetemp` directories gave 49, 69 and 90 passes. Combined with the initial 545 passes, the suite at the start of the run had **753 passed, 6 skipped** and no failures.

The browser script starts an isolated loopback server with synthetic positions. Keyboard checks covered the recap link, prompts, board answers, discard, focus restoration, individual removal and confirmed deletion. Chromium reported no console errors, horizontal overflow or axe-core WCAG 2.0/2.1 A and AA or 2.2 AA violations in 21 captures. Inspected the [empty state](img/own_mistakes/empty.jpg) and [phone removal dialog](img/own_mistakes/manage-390.jpg) along with the practice screens.

| Size | Standard | High contrast |
| --- | --- | --- |
| 1440 × 900 | [menu](img/own_mistakes/menu-1440.jpg) · [question](img/own_mistakes/question-1440.jpg) · [answer](img/own_mistakes/answer-1440.jpg) | [menu](img/own_mistakes/menu-contrast-1440.jpg) · [question](img/own_mistakes/question-contrast-1440.jpg) · [answer](img/own_mistakes/answer-contrast-1440.jpg) |
| 768 × 1024 | [menu](img/own_mistakes/menu-768.jpg) · [question](img/own_mistakes/question-768.jpg) · [answer](img/own_mistakes/answer-768.jpg) | [menu](img/own_mistakes/menu-contrast-768.jpg) · [question](img/own_mistakes/question-contrast-768.jpg) · [answer](img/own_mistakes/answer-contrast-768.jpg) |
| 390 × 844 | [menu](img/own_mistakes/menu-390.jpg) · [question](img/own_mistakes/question-390.jpg) · [answer](img/own_mistakes/answer-390.jpg) | [menu](img/own_mistakes/menu-contrast-390.jpg) · [question](img/own_mistakes/question-contrast-390.jpg) · [answer](img/own_mistakes/answer-contrast-390.jpg) |

The new tests use controlled scores for fresh comparisons and avoid extra simulated games. Physical devices, screen readers, other browsers and concurrent server processes sharing a file remain unverified. The two files are replaced independently, so a disk failure between writes can leave a habit summary without its practice positions.
