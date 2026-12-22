# Whole-game app checks

## Run locally

Use the repository root, its test environment and a current web bundle. If needed, build with `npm.cmd --prefix web run build`. The CLI uses consecutive seeds. To repeat a failure, use its printed seed with `--games 1`. Run with Python assertions enabled.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
.venv\Scripts\python.exe -m catan.server.soak --games 200 --seed 43000
$env:APP_SOAK_BROWSER = "1"
.venv\Scripts\python.exe -m pytest -q -s -p no:cacheprovider tests/app_soak/test_app_soak_browser.py
Remove-Item Env:APP_SOAK_BROWSER
```

The default `tests/app_soak` run includes three short games, disconnect tests and a replay regression. Set `APP_SOAK_LONG=1` for the same 200 games via pytest. Missing v6a-trader files skip the affected backend. Browser games require at least one format. Browser checks skip without the bundle or Chromium and use `web/.review/browsers` when available. They start a private loopback server, isolate the archive and replace the six screenshots below.

## Server results

All 200 games produced winners. The server rejected 200 duplicate moves and 1,937 late replies. All configurations reached the target count. Seeds 43000 through 43199 cover ten cycles of this table. Within each cycle the even seed disables player trades and the next seed enables them. Counts are distinct games, excluding reruns.

| Opponents in seat order | Trades off | Trades on |
| --- | ---: | ---: |
| Easy x3 | 10 | 10 |
| Medium x3 | 10 | 10 |
| Architect x3 | 10 | 10 |
| Scout x3 | 10 | 10 |
| Marshal x3 | 10 | 10 |
| Merchant x3 | 10 | 10 |
| Raider x3 | 10 | 10 |
| Second local human, Medium, Easy | 10 | 10 |
| Hard x3, v6a-trader Torch | 10 | 10 |
| Hard x3, v6a-trader portable | 10 | 10 |

The harness drives `Room.command`, bot decisions and broadcasts directly, without network or pacing delays. It pins model discovery to one backend per Hard game and rejects fallback. Humans choose from their received actions. Each game changes speed, repeats a move, drops a client during broadcast at revision 25, reconnects and restores a private save at revision 45. Human trade replies are resubmitted after the offer closes. The room has no undo.

Each move must advance exactly one revision and leave a legal decision for a connected human or bot, or end with a winner or the 500-turn limit. Checks compare each seat with the spectator and its own hand, check public discard and theft data, and balance each resource and each development card type including played cards. The final history must reconstruct all seat views. The public replay must round-trip through JSON with matching final board, turn, scores and winner.

## Chromium results

Each game used three automatic Hard opponents, trading on, entropy 42, a 150 ms AI pause and playback Off. Each reloaded once at the first human prompt from turn 25 onward and checked the entire reconnected frame. Desktop re-enabled Coach after reload. Each sent three offers, handled trade prompts and opened the recap, replay, next move, profile and daily puzzle in the same session. The checks fail on browser console errors, page exceptions, horizontal page overflow, stalled prompts and unreachable controls along these paths.

| Input and viewport | Board | Turns | Moves | Scores in seat order | Reviewed screenshots |
| --- | ---: | ---: | ---: | --- | --- |
| Mouse with Coach, 1440x900 | 1729 | 74 | 385 | 2, 10, 7, 8 | [Turn](img/app_soak/mouse-turn.jpg) / [Recap](img/app_soak/mouse-recap.jpg) |
| Touch, 390x844 | 1730 | 71 | 317 | 2, 6, 10, 6 | [Turn](img/app_soak/phone-turn.jpg) / [Recap](img/app_soak/phone-recap.jpg) |
| Keyboard only, 768x1024 | 1731 | 79 | 356 | 2, 4, 10, 8 | [Turn](img/app_soak/keyboard-turn.jpg) / [Recap](img/app_soak/keyboard-recap.jpg) |

## Defects and regressions

- **Disconnect during broadcast.** A failed socket write can raise Starlette's `WebSocketDisconnect`, escaping the broadcast and preventing the worker wake-up. The room now removes that socket and continues. Reproduce with `test_disconnect_does_not_interrupt_room[during_send]`, which drops one socket with code 1006 and checks delivery to the other.
- **Work queued for a departed client.** Removing the socket between scheduling and sending, or before a command acquired the lock, raised `KeyError`. The room now ignores both operations for disconnected clients. The same test covers `before_send` and `queued_move`.
- **False points in Key moments.** On board 1729, Blue bought the final card and the recap credited Violet with four points on that move. The chart compared visible points with the newly revealed final totals. Key moments now compare visible points across the move and the scoreboard retains the full result. `test_app_soak_hidden_points` reproduces the same error with three Medium seats on seed 5, where Gold's settlement appeared to give Blue three points. Rebuilt the web bundle.

## Verification and limits

The final `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` run passed 428 tests with five skips and one Starlette TestClient deprecation warning in 365.85 seconds. The opt-in browser file passed all four tests in 206.22 seconds. `.venv\Scripts\python.exe packaging/build.py --dry-run` listed the rebuilt assets and both portable model files.

The sandbox denied access to the shared pytest temp folder. For verification only, set `$env:TMP = $env:TEMP = (New-Item -ItemType Directory -Force web/.review/soak-tmp).FullName` in a fresh shell. The initial desktop test exceeded its 60-second server teardown budget during background replay analysis. The harness now allows 180 seconds for shutdown without changing prompt deadlines.

No known app defects remain from these runs. Coverage excludes physical phones, assistive technology, other browsers, packaged executable play, remote network behavior and exhaustive action combinations. The browser checks open a puzzle without solving it. The privacy checks cover direct disclosures in the wire format, not deductions from public play.
