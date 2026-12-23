# Your decisions

Build with `npm.cmd --prefix web run build` and run `.venv\Scripts\python.exe -m catan.server`. Finish a four-seat game with a local human and a usable Hard model. Coach can be off. **Game recap** opens automatically. **Your decisions** shows progress, then the number of non-forced decisions compared and how often you played the coach's first choice. Medium-only games show a short explanation.

Select a row to see the position immediately before the move. **1** marks the move played and **2** marks the alternative. Select either to highlight it. Actions without a board location have numbered labels below the board. Escape returns to that row. In hot-seat play choose **Review as** your color, pass the device, then choose **Show my review**. Close the private review before passing again.

## What the estimates mean

- Replay the room's moves to recover each decision with more than one legal action. Only the acting seat's observation, legal actions and played move enter the comparison. Opponent hands, the deck and future dice are sampled independently of actual play.
- Screen the played move against the coach's shortlist (Hard's pick plus the leading policy moves, up to five distinct candidates) in two sampled worlds. All branches in a world share the same initial deal and dice stream. The puzzle comparison's separate dice stream keeps rolls paired across steals. Use the coach's continuation through the next building opportunity or 36 actions, then the seat's value estimate or actual simulated outcome.
- Freeze the strongest alternative for each decision. Take the eight largest positive preliminary gaps. Compare each frozen pair on **20 fresh worlds** using a separate deterministic random stream. Report only fresh means. The match count refers to Hard's first pick, which can differ from the strongest simulated alternative.
- Let each paired difference be the alternative's estimate minus the played move's estimate. Require its mean to exceed **both 4 percentage points and 3 sample standard errors** (sample standard deviation of those differences divided by √20). Rank by that fresh mean and show at most five. If none pass, the recap says no clear mistakes were found. This rule filters simulation noise. It cannot measure model bias or guarantee the best legal move was considered.

## Lifetime and privacy

The recap sends the seat token as the first message on `/api/games/{code}/review`. The server derives the seat from that token and rejects unknown, remote, spectator and unfinished seats. In hot-seat mode the connection starts only after the pass screen. Completed results stay in room memory per seat. No review data goes into ordinary game frames, saves, history or exports. A public replay alone cannot retrieve a review. The shared device still holds local seat tokens, so the pass screen assumes trusted players.

One dedicated worker checks for live bot computations between decisions. A review has a 60-second wall-clock limit including queue time. Closing the review, leaving or starting another game closes the connection and cancels further work. A comparison already running can finish. Reopen the recap to retry.

## Local verification

One 469-move game, 79 turns, board 1729, entropy 42, trading on, three Medium opponents. Seat 1 used `soak.choose` with random seed 99. Wall time for `list(game_review.review(room, 0))` included loading the selected v6a-trader model and reconstructing positions, excluding the public archive, network and UI. One CPU thread per math library.

| Hard backend | Seconds | Compared | Matched | Shown |
| --- | ---: | ---: | ---: | ---: |
| Torch | 3.24 | 74 | 23 | 2 |
| Portable | 1.70 | 74 | 23 | 2 |

Both flagged the same two decisions with identical estimates. These are single runs. Both use the coach's shared NumPy value evaluator.

Playwright completed a separate 464-move game at each size against three Medium opponents with delays and motion off. Both compared 38 decisions, matched 14 and showed two. Tab, Enter and Escape reached the comparison, switched moves and restored focus. No console errors or horizontal overflow appeared. Axe found no WCAG 2.0/2.1 A or AA violations on either recap or position. The recap was also resized to 768 × 1024.

| Reviewed screens | Recap | Position |
| --- | --- | --- |
| 1440 × 900 | [Recap](img/game_review/recap-1440.jpg) | [Board](img/game_review/position-1440.jpg) |
| 390 × 844 | [Recap](img/game_review/recap-390.jpg) | [Board](img/game_review/position-390.jpg) |

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/game_review
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.venv\Scripts\python.exe packaging/build.py --dry-run
```

The five focused tests passed in 9.52 seconds, including a Chromium hot-seat check. The default suite passed 437 tests with five skips and one Starlette TestClient deprecation warning in 361.19 seconds. The dry run included the rebuilt web assets and portable model. Verification used a writable temp folder under `web/.review` and single-threaded BLAS, OpenMP and MKL. No new dependencies.

Physical phones, assistive technology, other browsers, packaged executable play, and performance under sustained concurrent play remain unverified.
