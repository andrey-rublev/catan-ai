# Mixed-rival offers

**Passed its release gate, 2026-12-26. It is the Hard AI `v11a-offers`**, the networks and whole-turn search of v11a-both with
`trade_search="offers2"`. The screens below came first.

| Release gate, seeds from 2,760,000,000,000 (spent) | Result | Needed |
|---|---:|---:|
| One candidate vs three v11a-both | 1,359/4,800 = 28.31% (27.06–29.60%) | lower bound above 25% |
| Candidate vs three heuristics | 1,646/2,400 = 68.58% | at most 24 fewer than v11a-both |
| v11a-both on the same boards | 1,518/2,400 = 63.25% | |
| p95 for trades and builds, one pinned laptop core | 39.3 and 44.3 ms | below 50 ms |

The intervals in this table are Wilson intervals over games. Everything below was written before the gate.

## Rules fixed before play

All seed offsets below are inclusive and relative to 2,750,000,000,000.
Keep the checkpoint's internal planner seed. Player trades and the room opening
restriction apply throughout. No release gate or repeat of the previous candidate.

* Collect on offsets 0–223 with three different rivals per game, cycling the
  seven kinds. Train on the first 168 whole games and validate on the last 56.
  Compare one pooled logistic fit against a mixture of Hard and heuristic
  logistic fits with a separate posterior per rival, initially 1/7 Hard.
  Only earlier public replies to offers actually made can update it. Choose
  lower mean of the seven per-kind held-out log losses, pooled on a tie.
  Keep the training fit. One look after all validation games.
* Profile on offsets 1000–1099 as needed. Use separate batches of 20 fresh
  boards starting at 2000 for development timing. Use the release timer
  on one pinned idle core with one math thread. Require both p95s ≤42 ms
  before screening. Timing changes use new boards. No selection on wins.
* Screen once against three Hard on offsets 100000–100299, four rotations
  each. Stop below 330 wins in 1,200. If passed, screen once against three
  heuristics on 200000–200299, same four rotations for candidate and Hard.
  Stop if the candidate wins more than 12 fewer games. Count only focal
  wins. Read results only after each entire stage. No variants on these
  boards. A pass leaves the release gate to the orchestrator.
* Report 95% intervals resampling whole games or boards, keeping paired
  rotations together. Use offset 300000 for bootstrap randomness.
  New test fixtures use offsets 400000–400099.

## Reply experiment

The collector played a heuristic seat using random choices among up to ten
exchanges with positive whole-turn gains. It used actual play, including
forced declines. Each of Hard, Medium, City, Road, Army, Port and Raider
appears in 72 training and 24 validation games. Rows cover only rivals with
a nonzero public chance of payment and proposals before the proposer's
eighth visible point. There were 20,774 training replies and 7,396 held-out replies.

Both fits use holding odds and the original rollout features with three
deals. They add the public leader test, quantities, score, hand size,
resource groups and how often paying would improve the rival's available
builds. The latter draws 16 hands from the aggregate unseen cards, skips
hands that cannot pay and adds half a hit in one extra trial. It uses the
same public build eligibility rules as the heuristic family.

The adaptive fit uses one component for Hard and one for the six kinds
sharing the heuristic reply rule. Fitting uses known training labels.
Prediction has no rival label. For each responding seat, multiply its two
prior probabilities by each component's likelihood of the observed reply
and normalize. The next offer uses these updated weights. Beliefs reset
when the seat or board changes or the turn goes backwards. Use one trader
per focal seat, with decisions in game order. A caller that skips forced
moves may miss the final unanimous refusal of a turn. The gate bypasses
its history-blind decision cache for this mode.

### Held-out log loss

Values in parentheses are 95% percentile intervals. The reply results
use 4,000 whole-game bootstrap samples, keeping the weights fixed and all
seats and offers in order. A lower loss is better.

| Rival | Pooled | Adaptive |
|---|---:|---:|
| Hard | 0.1464 (0.1035–0.1916) | 0.1381 (0.1004–0.1774) |
| Medium | 0.1085 (0.0780–0.1453) | 0.1064 (0.0764–0.1434) |
| City | 0.0868 (0.0643–0.1133) | 0.0861 (0.0634–0.1129) |
| Road | 0.0817 (0.0574–0.1070) | 0.0805 (0.0554–0.1067) |
| Army | 0.1037 (0.0682–0.1429) | 0.1024 (0.0664–0.1425) |
| Port | 0.0719 (0.0496–0.0975) | 0.0718 (0.0493–0.0976) |
| Raider | 0.0616 (0.0469–0.0779) | 0.0606 (0.0449–0.0776) |
| Equal-weight mean | 0.0944 (0.0825–0.1064) | 0.0923 (0.0803–0.1045) |

**Adaptive selected.** Its paired difference from pooled was −0.0021 (−0.0040 to −0.0004).
This comparison selects the fit. It does not estimate the benefit in wins.
The collector's offers and the final search's offers can differ.

### Calibration

Each cell shows a percentage and its 95% interval. Bins use predicted
percentages, inclusive at the lower end. Counts are actual observations.
Empty bins in resamples are omitted. Sparse bins can give degenerate
intervals, especially when all replies agree. Even the selected model
overestimates Hard in the two highest bins, which together contain
only 19 replies.

#### Hard

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 819 | 0.8 (0.7–0.9) | 1.6 (0.7–2.6) | 816 | 0.9 (0.8–1.1) | 1.5 (0.7–2.3) |
| 5–20 | 151 | 10.6 (10.0–11.4) | 7.9 (3.1–13.8) | 152 | 10.5 (9.8–11.2) | 7.2 (3.2–11.4) |
| 20–40 | 35 | 27.2 (25.3–28.9) | 17.1 (2.9–35.7) | 40 | 27.5 (25.3–29.5) | 22.5 (8.6–40.4) |
| 40–60 | 12 | 47.9 (44.8–52.6) | 25.0 (0.0–50.0) | 10 | 48.7 (45.3–54.7) | 20.0 (0.0–46.2) |
| 60–100 | 10 | 77.9 (73.1–82.2) | 40.0 (9.1–71.4) | 9 | 78.4 (72.0–83.9) | 44.4 (10.0–80.0) |

#### Medium

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 804 | 0.8 (0.7–0.9) | 0.5 (0.1–1.0) | 808 | 0.7 (0.6–0.8) | 0.5 (0.1–1.0) |
| 5–20 | 155 | 9.7 (9.1–10.3) | 12.9 (5.8–20.7) | 149 | 9.6 (9.0–10.1) | 12.8 (5.7–21.1) |
| 20–40 | 34 | 27.3 (25.7–28.7) | 29.4 (12.9–43.2) | 37 | 28.4 (26.2–30.6) | 29.7 (16.2–42.9) |
| 40–60 | 8 | 44.9 (41.8–50.3) | 37.5 (0.0–100.0) | 6 | 43.4 (40.5–44.2) | 33.3 (0.0–100.0) |
| 60–100 | 13 | 75.2 (70.3–79.3) | 84.6 (69.2–100.0) | 14 | 76.9 (70.8–80.9) | 85.7 (70.6–100.0) |

#### City

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 902 | 0.8 (0.7–0.9) | 0.6 (0.1–1.1) | 918 | 0.7 (0.6–0.9) | 0.5 (0.1–1.1) |
| 5–20 | 150 | 9.3 (8.8–9.9) | 10.0 (4.2–16.7) | 132 | 9.4 (8.9–10.0) | 10.6 (4.2–17.6) |
| 20–40 | 24 | 25.7 (24.1–27.4) | 20.8 (5.3–40.0) | 26 | 26.7 (25.2–28.1) | 26.9 (11.8–44.4) |
| 40–60 | 13 | 46.0 (43.4–48.2) | 61.5 (36.4–90.0) | 13 | 47.4 (45.3–49.7) | 53.8 (25.0–83.3) |
| 60–100 | 8 | 78.5 (72.8–82.7) | 87.5 (60.0–100.0) | 8 | 80.8 (75.1–85.7) | 87.5 (60.0–100.0) |

#### Road

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 882 | 0.8 (0.7–1.0) | 0.2 (0.0–0.6) | 895 | 0.8 (0.6–0.9) | 0.2 (0.0–0.6) |
| 5–20 | 176 | 9.1 (8.5–9.8) | 10.2 (5.0–15.7) | 162 | 8.8 (8.2–9.6) | 11.1 (5.5–17.0) |
| 20–40 | 22 | 25.7 (23.5–27.9) | 18.2 (5.0–34.6) | 21 | 25.3 (22.9–27.7) | 19.0 (5.3–33.3) |
| 40–60 | 10 | 48.0 (44.8–50.9) | 40.0 (0.0–75.0) | 12 | 47.4 (45.1–50.1) | 33.3 (0.0–69.2) |
| 60–100 | 8 | 72.4 (64.6–78.6) | 87.5 (50.0–100.0) | 8 | 75.9 (67.5–81.4) | 87.5 (50.0–100.0) |

#### Army

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 924 | 0.8 (0.7–0.9) | 1.0 (0.4–1.7) | 929 | 0.7 (0.6–0.8) | 0.8 (0.2–1.4) |
| 5–20 | 166 | 9.4 (8.7–9.9) | 12.7 (7.0–18.4) | 158 | 9.2 (8.4–9.9) | 14.6 (8.7–20.8) |
| 20–40 | 21 | 26.9 (24.1–30.3) | 19.0 (0.0–34.4) | 23 | 26.4 (23.7–28.8) | 17.4 (0.0–31.6) |
| 40–60 | 4 | 49.7 (40.2–58.5) | 50.0 (0.0–100.0) | 4 | 48.5 (41.4–57.1) | 25.0 (0.0–100.0) |
| 60–100 | 9 | 72.6 (67.0–75.8) | 77.8 (45.5–100.0) | 10 | 73.9 (69.4–76.7) | 80.0 (50.0–100.0) |

#### Port

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 838 | 0.8 (0.7–0.9) | 0.2 (0.0–0.8) | 845 | 0.8 (0.7–0.9) | 0.2 (0.0–0.8) |
| 5–20 | 146 | 9.6 (9.1–10.1) | 8.2 (4.6–12.0) | 139 | 9.4 (8.7–10.1) | 8.6 (4.8–12.7) |
| 20–40 | 28 | 26.9 (24.6–29.2) | 14.3 (3.6–28.1) | 25 | 26.2 (24.3–28.3) | 12.0 (0.0–31.3) |
| 40–60 | 7 | 48.9 (45.0–53.6) | 28.6 (0.0–60.0) | 9 | 46.7 (43.3–51.0) | 33.3 (0.0–62.5) |
| 60–100 | 3 | 73.6 (66.3–87.7) | 100.0 (100.0–100.0) | 4 | 71.3 (61.8–88.3) | 75.0 (0.0–100.0) |

#### Raider

| Band (%) | Pooled n | Predicted | Accepted | Adaptive n | Predicted | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 802 | 0.7 (0.6–0.8) | 0.1 (0.0–0.4) | 812 | 0.7 (0.6–0.8) | 0.1 (0.0–0.4) |
| 5–20 | 161 | 9.3 (8.7–10.1) | 2.5 (0.0–5.8) | 147 | 8.9 (8.4–9.6) | 2.7 (0.0–6.3) |
| 20–40 | 37 | 27.3 (25.7–28.7) | 18.9 (7.1–35.3) | 40 | 26.2 (24.4–27.8) | 17.5 (6.7–32.4) |
| 40–60 | 10 | 46.3 (44.2–48.7) | 30.0 (0.0–61.5) | 12 | 48.7 (46.8–51.0) | 33.3 (9.1–58.9) |
| 60–100 | 4 | 70.7 (60.1–89.9) | 75.0 (0.0–100.0) | 3 | 77.7 (70.3–91.2) | 66.7 (0.0–100.0) |

## Search and speed

The four-game instrumented profile on offsets 1000–1003 showed that
the slowest eligible builds paid for both a search over exchanges and
the full planner. Ranking exchanged hands was the biggest part of the
extra work on those calls. See `runs/offers2/profile-1000.prof` and the
per-decision columns in `tools/offer_profile.py`. An initial profile
attempt stopped on a field-name collision before the profile completed.
Only the new mode was profiled.

The new mode retains the planner's search settings and the original
small ranker. It lists up to 24 plans per hand, sends the top 40 ends
plus the current hand's best ten to the full network, asks about eight
offers and compares three. It ignores chances below 2.5%. One-for-two
requests enter the ranking only once at least one rival has posterior
Hard probability of at least half. They otherwise displace exchanges
the heuristic family could accept. It skips the list entirely from
eight visible points, when both families always decline. Unchanged
hands, scores and sampled build features survive refusals. Probabilities
are recomputed from the current beliefs. The existing negotiator still
answers offers. Without native support the mode falls back to selective.

### Pinned timing

On offsets 2000–2019 the release timer ran the portable candidate
uncached against three Medium seats, rotating the focal seat. No other
task workers or tests ran. The same decision can enter both groups.
Intervals use 4,000 resamples of the 20 games, repooling calls each time.

| Gate group | Calls | p95 ms (95% interval) | Target |
|---|---:|---:|---:|
| Trade | 1,185 | 32.86 (30.58–36.86) | ≤42 |
| Build | 1,370 | 39.39 (34.77–44.87) | ≤42 |

Both point estimates passed. The build interval crosses the threshold.
The timer and screen share a code, checkpoint and data fingerprint in
`runs/offers2/time-2000.json` and `runs/offers2/rule.json`.

## Reproduce

From the repository root with the installed v11a-both checkpoint and
compiled library, use the steps below in order. Collection and screen
commands reuse complete atomic records under `runs/offers2/`. A partial
timing batch restarts in full. The timer needs a quiet machine. The
profile command now profiles the final search. The original diagnostic
preceded the smaller shortlist, filters and build-feature cache.

```powershell
.venv\Scripts\python.exe tools/offer_data.py collect
.venv\Scripts\python.exe tools/offer_data.py fit
.venv\Scripts\python.exe tools/offer_profile.py 1000
.venv\Scripts\python.exe tools/offer_screen.py time 2000
.venv\Scripts\python.exe tools/offer_screen.py head 2000
# Only if the head result passes
.venv\Scripts\python.exe tools/offer_screen.py paired 2000
```

Do not reuse the screen boards with another candidate. The program
checks the passing timing fingerprint before starting either stage.
The screen uses the release board worker with player trades enabled.
Each 95% interval uses 10,000 draws of 300 boards with replacement.
Keep all rotations of each board together and pair both traders when
estimating a difference.

## Screen results

| Field | Focal wins | Win rate (95% interval) | Decision |
|---|---:|---:|---|
| Candidate vs three Hard | 352/1,200 | 29.33% (27.08–31.58%) | Passed, ≥330 |
| Candidate vs three Medium | 812/1,200 | 67.67% (64.92–70.42%) | Passed paired rule |
| Hard vs the same three Medium | 743/1,200 | 61.92% (59.00–64.83%) | Control |

The paired candidate minus Hard difference was **+69 wins** (95% interval
+31 to +106), or **+5.75 percentage points** (+2.58 to +8.83). The floor
was −12 wins. Both stages used the same frozen inputs. There was no
interim tally or second candidate. These results cover the whole change.
They do not isolate the effect of the reply model or establish win rates
against the five styles individually.

### Seeds used

| Purpose | Inclusive range |
|---|---|
| Fit | 2,750,000,000,000–2,750,000,000,167 |
| Validation | 2,750,000,000,168–2,750,000,000,223 |
| Diagnostic profile | 2,750,000,001,000–2,750,000,001,003 |
| Pinned timing | 2,750,000,002,000–2,750,000,002,019 |
| Hard screen | 2,750,000,100,000–2,750,000,100,299 |
| Paired heuristic screen | 2,750,000,200,000–2,750,000,200,299 |
| Bootstrap generator | 2,750,000,300,000 |
| New regression fixtures | 2,750,000,400,000–2,750,000,400,002 |

Existing suite fixtures retain their own seeds. The experiment changed
neither those fixtures nor the checkpoint's internal random streams.

## Verification

The full pytest suite ran in four parallel parts with one math thread
per worker. The parts passed 139, 140, 211 and 227 tests respectively,
with five skips in the third and one in the fourth. Total **717 passed,
6 skipped, 0 failed**. The second part included all of `tests/offers`,
`tests/expert_level` and `tests/offers2` with no skips. The new tests
cover equal-size hidden-hand swaps with independent predictors, posterior
updates on acceptance and unanimous refusal, reset and repeat observation,
fallback, Expert replacement, and Torch, portable and gate action parity.
Exact part arguments and output are in `runs/offers2/testlogs/`.

```powershell
.venv\Scripts\python.exe -m pytest -q tests/offers2 tests/offers tests/expert_level
```

## Release check

Done, see the top. Not to be rerun. Both sides
load the same checkpoint. Only the candidate gets `--offers2`. The gate
hashes the mixed coefficients and ranker. Its reserved, unused ranges
start at 2,760,000,000,000 with offsets 0–1199 for Hard, 2000–2599
for paired heuristics and 3000–3019 for timing.

```powershell
.venv\Scripts\python.exe -m catan.rl.release_gate --name offers2-vs-v11a-both --candidate checkpoints/v11a-both/best.pt --candidate-sha f2c2111b012c27c475f9531e554aad3c5942ab93aa1195b0dd4d2f3a45f334d4 --champion checkpoints/v11a-both/best.pt --champion-sha f2c2111b012c27c475f9531e554aad3c5942ab93aa1195b0dd4d2f3a45f334d4 --offers2 --seed 2760000000000 --workers 6
```
