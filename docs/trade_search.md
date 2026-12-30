# Search for player trades

## Diagnosis before selection

I prioritized **replies**. Hard had 1,201 payable decisions in 24 self-play
games. On 192 of its 974 declines the modeled exchange was worth more
than one percentage point to the responder. On 146 of those 192, the
proposer gained at most one point. Conversely, 37 of 227 accepted offers
looked worse than declining by more than one point. There were only 124
confirmed trades. Searching replies can both avoid bad exchanges and
find opportunities the old policy never sends to confirmation.

The room rule suppresses offers through turn 12. All matches used
`player_trades=True` and `room_moves`. The baseline used 24 distinct
all-current boards starting at 9,800,010,000 and all four Hard seats on
the first 12 of those boards against three heuristics. Identical
deterministic Hard seats need just one game per self-play board.
The mixed field was 28/48 Hard wins (58.33%, Wilson 44.28–71.15%).
This small sample served for diagnosis only.

| Per game | Four current Hard | One current Hard vs three heuristics |
| --- | ---: | ---: |
| Table offers | 30.58 | 30.81 |
| Table accept actions | 9.46 | 8.13 |
| Table confirmed exchanges | 5.17 | 4.69 |
| Per Hard seat, offers | 7.65 | 6.58 |
| Per Hard seat, accepts | 2.36 | 1.90 |
| Per Hard seat, confirms as proposer | 1.29 | 1.04 |
| Per Hard seat, selected as partner | 1.29 | 0.85 |
| Hard offers per end turn | 0.402 | 0.353 |
| Hard ends one short of nearest build | 1,293/1,827 (70.8%) | 610/896 (68.1%) |
| Hard ends one short of any build | 1,400/1,827 (76.6%) | 651/896 (72.7%) |

Each acceptance is a reply. Several may refer to one offer. Gaps count
missing resource cards before bank conversion for the heuristic's public
build goals, including roads and development cards. An already affordable
goal makes the nearest gap zero. Only explicit END_TURN actions count.

### Who gains

All deltas below are modeled changes in win probability in percentage
points, conditional on the responder being selected. Both branches start
with the same sampled cards, deck and dice. The comparison is **exchange
minus no exchange** even when the observed action was decline. A positive
delta on a decline indicates a possible missed opportunity. Forced replies
are excluded. Estimates are noisy, especially around zero.

| Field and Hard action | Payable | Up / flat / down | Above +1 / below −1 | Mean responder | Mean owner |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hard, accept | 227 | 155 / 1 / 71 | 121 / 37 | +1.29 | +0.47 |
| Hard, decline | 974 | 366 / 1 / 607 | 192 / 414 | −0.96 | +1.30 |
| Heuristics, accept | 91 | 58 / 1 / 32 | 43 / 15 | +1.04 | +0.68 |
| Heuristics, decline | 490 | 182 / 1 / 307 | 110 / 233 | −1.21 | +1.38 |

On confirmed trades, these estimates come from the Hard responder's
snapshot when possible, otherwise from the Hard proposer's confirmation.
The other seat is always simulated. The two value predictions need not
sum to a constant. Gains do not establish which choice would win a game.

| Actual exchanges | Proposer up | Partner up | Mean proposer | Mean partner |
| --- | ---: | ---: | ---: | ---: |
| Hard with Hard, 124 | 71 | 82 | +0.64 | +1.08 |
| Hard offering to heuristic, 50 | 35 | 27 | +3.73 | +0.13 |
| Heuristic offering to Hard, 41 | 26 | 31 | +0.46 | +1.79 |

## Design

`TradeBot(weights, search, trade_search="selective")` opts in with the
unchanged v3a-combined planner and 330-action weights. The default remains
`None`. With ordinary legal moves only, both paths call the same planner.
Negotiation receives just the actor's snapshot and legal actions.

* **Replies.** Reserve publicly pledged cards, then use the planner's
  determinization for the unknown cards and deck. Clone each of six
  simulated worlds and pair dice streams across branches. Let the usual
  rollout heuristic play until the actor's next main phase or game over.
  Use terminal scores or the existing value head for each side. Accept
  if our gain exceeds 1.2 points plus 55% of any proposer gain. Add 15
  percentage points to that weight per point of scoreboard deficit
  against the proposer. Refuse proposers at eight visible points.
* **Proposals.** The high frequency of near builds and the positive
  proposer estimate motivated looking before a bank trade, road or
  development purchase as well as before passing. Keep scoring placements,
  special cards and late non-pass moves intact. Target immediate builds.
  Rank by build priority, replacement income, card type and quantity.
  For up to five terms, sample 12 allocations from the public resource
  pool and count how often some rival improves its heuristic build score.
  As the reference policies reject public leaders, skip proposing as one.
  Multiply the acceptance frequency by the estimated build benefit above
  passing, in heuristic units. Require more than 0.35 plus 0.5 per prior
  offer. Retry different terms up to the engine cap of three, stop after
  a confirmed deal and never repeat an ID that turn.
* **Confirmation.** Compare each accepter with cancellation on the same
  worlds. Score our gain plus a 1.8-point allowance for completing a
  build, less 35% of positive rival gain. Per point the rival leads us,
  add 15 percentage points to that penalty weight and subtract another
  0.4 points. Reject rivals at eight visible points unless we have nine
  ourselves. Cancel unless the best eligible score is positive.

Independent local generators derive their seeds from planner seed, turn
and seat. No planner or negotiation step draws from the live game RNG.
Public supply, hand sizes and existing accepts constrain sampling. It
doesn't infer everything from past moves. In particular the simulations
lack the owner's private same-turn dev purchases when responding, assume
no further deals, and do not model whether the proposer would choose
another accepter. Human acceptance probabilities remain uncalibrated.

## Screen and freeze

The local tracked files and available run, checkpoint and agent text
records showed no prior experiment using the screen or confirmation
ranges. This check cannot cover unpublished runs on other machines.
The screen used 72 boards from 9,800,000,000, all four rotations per
board against three current Hard opponents. Most wins selected the
policy, breaking ties in table order.

| Policy | Reply margin | Rival weight | Offer two for one | Wins | 95% Wilson |
| --- | ---: | ---: | --- | ---: | ---: |
| selective | 1.2 pp | 55% | No | 93/288 (32.29%) | 27.16–37.89% |
| active | 0.4 pp | 25% | Yes | 84/288 (29.17%) | 24.22–34.66% |

`runs/trade-search-39/frozen.json` records the selected **selective**
policy, screen totals, planner settings and source hashes. Its SHA-256
is `bf63a1f05cf35043648a2dbb2327957f42d751842b2768568eb055819bc55dbd`.
Screen results are subject to selection bias.


## Independent gate

**Passed.** The single confirmation covered seeds 9,850,000,000 through
9,850,000,599 in every field. Each board was played in all four rotations.
No draws occurred. The runner cached deterministic planner calls within
a board only, keyed by the full acting snapshot and ordinary legal moves.
Each game had its own engine and random stream.

| Focal seat vs three opponents | Wins | Win rate | 95% Wilson | Wins by seat 0–3 |
| --- | ---: | ---: | ---: | --- |
| selective vs current Hard | 728/2,400 | 30.33% | 28.53–32.20% | 193, 200, 163, 172 |
| selective vs heuristic | 1,346/2,400 | 56.08% | 54.09–58.06% | 324, 316, 362, 344 |
| current Hard vs heuristic | 1,239/2,400 | 51.63% | 49.62–53.62% | 301, 296, 323, 319 |

The first lower bound clears 25%. The heuristic difference is +107 wins
or **+4.46 percentage points**, above the −1 point floor. Wilson intervals
treat games as independent. Accounting for rotation dependence by taking
the mean of four outcomes per board and using ±1.96 standard errors over
600 boards gives 28.74–31.92% against Hard and +2.38 to +6.54 points for
the paired difference against heuristics.

| Per focal seat | Offers / end turn | Accepts / game | Confirmed as proposer / game |
| --- | ---: | ---: | ---: |
| selective vs current Hard | 0.375 | 2.02 | 2.92 |
| selective vs heuristic | 0.323 | 2.33 | 2.63 |
| current Hard vs heuristic | 0.383 | 2.66 | 1.05 |

Offers averaged below the current policy in both fields, well within the
one-extra-offer allowance. Against heuristics the largest visible change
was converting more of our own proposals into deals. No separate ablation
establishes how much of the gain came from replies versus proposals or
confirmation. A useful follow-up would disable one decision at a time on
new matched boards.

### Timing and trades off

After match workers exited, one pinned CPU timed complete non-forced
`TradeBot.act` calls over 20 games against heuristics from 9,850,002,400,
rotating the candidate seat. Proposal opportunities include the ordinary
planner even if it builds or passes. Timings exclude loading, legal move
generation, forced declines, transport and room playback.

| Calls | Count | p95 ms | Max ms |
| --- | ---: | ---: | ---: |
| Proposal available | 759 | 23.06 | 44.47 |
| Reply | 207 | 10.20 | 14.15 |
| Confirmation | 51 | 19.71 | 22.88 |
| All | 1,017 | 20.39 | 44.47 |

All 596 focal actions matched the current bot with trades disabled across
eight more games starting at 9,850,002,420. This is a sample check in
addition to sharing the original code path. Recorded baseline, screen and
confirmation worker CPU totaled about 3.75 hours, excluding startup,
timing and tests. Confirmation took 37.3 minutes on six single-thread
workers.

## Checkpoint and integration still needed

The gated script created `checkpoints/v3a-trader/best.pt` in a new
directory, verified the pending weights and planner, then created the
final path with an exclusive hard link. An existing directory or file
stops publication. All 36 tensors and the search configuration match
v3a-combined. The new top-level `trade_search` field is `"selective"`.
The artifact SHA-256 is
`2bf413dd9825e8008e1dc94662314aa0c587ec4d0fdc8b69a496229414ca2cb8`.

1. **Torch server.** The existing newest-readable-best lookup already
   resolves to this file locally. `load_model` currently discards the new
   field. Preserve it as optional metadata, default absent to `None` and
   validate against the supported policies. In `NeuralBot`, for a flagged
   greedy legacy model with room trades enabled, route the full legal
   list to `TradeBot(model.cpu_weights(), model.search,
   trade_search=model.trade_search)` before the old pending-offer and
   end-turn heuristic branches. Keep the room's opening filter, planner
   access for coaching, unflagged and v5 behavior and trades-off dispatch.
2. **Portable.** Export the same arrays with the optional flag in the
   JSON manifest next to `search`. Validate it in `PortableModel`, pass it
   to `PortableBot`'s `TradeBot` when enabled, and keep old manifests
   defaulting to `None`. Update the export source, portable lookup and
   packaged assets to the trader NPZ and manifest. Include both negotiation
   modules and their NumPy dependencies in the frozen build.
3. **Verify before serving.** Compare the two adapters with the direct
   bot on identical room moves, including retries, multiple accepters,
   cancellation, trades off and fallback. No server, portable or packaging
   change was made here. Existing adapters still negotiate by heuristic.
   Actual room latency, packaged parity and play against humans are untested.

## Reproduction

From a clean checkout with the repo RL and test extras and the original
champion available, the following commands reproduce known seeds. They
are not a fresh gate. The baseline creates a new run directory. Screen
and confirmation refuse to reuse their result files. The recorded
confirmation used `--publish` once. Omit it for reproduction.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -u -m catan.rl.trade_search_baseline
.venv\Scripts\python.exe -u -m catan.rl.trade_search_gate screen
.venv\Scripts\python.exe -u -m catan.rl.trade_search_gate confirm
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

Local evidence under `runs/trade-search-39/` includes `baseline.jsonl`
(per-game counts and payable reply deltas), `screen.jsonl`, `frozen.json`,
`confirmation/boards.jsonl` and `confirmation/audit.json`. The checkpoint
also contains the confirmation audit in `metrics`. The new tests use small
synthetic weights and require no installed checkpoint.

The full suite finished with 386 passes, one skip and one existing
Starlette deprecation warning. The sandbox denied access to the shared
`pytest-of-<user>` directory. I pointed process-local `TMP` and `TEMP` to a
fresh directory under `runs/trade-search-tests-*` and used the pytest
command above with no extra pytest settings.
