# Task 63 • Predict the winner from the draft

**Missed its screen, 2026-12-27:** 583 of 2,400 = 24.29% (Wilson 22.62% to 26.05%) against three v11a-both, 612 needed. It stopped there, as planned. Not to be rerun.

The [brief](../tasks/63_draft_winners.md) fixes the design and decision before implementation. The [opening model](../catan/rl/next63.py) predicts which of four seats will win from the public board between the last setup road and the first roll. It learns from the winners of games played entirely by v11a-both with player trades.

## PC command

From the repository root, after the previous run and any release gate finish, run once in PowerShell. Repeat the same command after an interruption.

```powershell
.venv\Scripts\python.exe -u -m tools.next63 --workers 28
```

The [runner](../tools/next63.py) requires the existing matching native library and `checkpoints/v11a-both/best.pt` (SHA-256 `f2c2111b012c27c475f9531e554aad3c5942ab93aa1195b0dd4d2f3a45f334d4`). It reuses the matching released portable pair or exports a private copy under `runs/next63/run` using the repo's Torch environment. The champion stays fixed even if v10b passes. No GPU job is needed. Each CPU worker uses one math thread.

Allow **1 GiB free disk** for about 51,000 small JSON files and an optional 17 MB export. The full run is **about 4–17 hours** at an assumed aggregate 1–4 games/s. The early decision needs about 1–4 hours. These extrapolations use prior native match estimates. The 5 h 50 min and 23 h 45 min cutoffs count from the first invocation, including downtime. Missing either cutoff ends the run without promotion.

## What changes

Hard's existing forecast gives four finalists. Complete the draft from each site against two inexpensive reply policies. A regression with one common set of coefficients scores each of the four seats. A softmax turns the scores into win probabilities. The focal seat's mean probability and its original forecast score have equal weight. The learned model sees production, complementary resources, number coverage, ports, reachable expansion sites, hand sizes and seat order. It never reads the opponents' cards. Roads and all subsequent play retain Hard's original choices, including the two networks, deep budget and negotiation.

## Read the result

* Training begins at 2,701,000,000,000. Fit on 12,000 games, omitting draws. The screen starts at 2,702,000,000,000. Stop below **612 wins in 2,400**.
* On success, extend training to 48,000 games total and refit. Play **2,400 fresh boards × four seats** from **2,700,000,000,000**. Both matches rotate one candidate against three v11a-both with player trades. Draws count as no win. No screening games enter this score.
* Only **2,496/9,600 or more** with both 95% lower bounds above 25% qualifies. The runner reports a Wilson interval and an interval using boards as the independent units.

Use one invocation at a time. Keep the weights, native library, engine, bots, RL code and Python/NumPy versions fixed. `rule.json` binds these inputs and the seed plan. The parent atomically replaces files after a training game or a complete match board. It replays missing work and loads saved fits in seed order. On a normal stop read **`runs/next63/run/summary.json`**. A miss or timeout also exits normally. Only `passed: true` with `outcome: release_gate` warrants a separate fresh release gate. The candidate is the pinned Hard model plus `DraftOpener` with the coefficients from `match-model.json`. The current gate would need an adapter for that wrapper. Run the gate against the then-current champion and check laptop latency before considering installation.

## Local checks and limits

```powershell
.venv\Scripts\python.exe -m tools.next63 --smoke --workers 1
.venv\Scripts\python.exe -m tools.next63 --smoke --workers 1
.venv\Scripts\python.exe -m pytest -q tests/next63
```

Under load on the laptop, smoke took 16.43 seconds including startup. Resume took 2.15 seconds with all ten file hashes and modification times unchanged. It uses two training games, one screen game and one deciding game in a separate range from 2,703,000,000,000. It exercises both fits, the actual candidate's draft, saving and scoring. Heuristic bots stand in elsewhere. It always reports `passed: false`. All ten focused tests passed. They include a check of the production rotation with lightweight players and a comparison of every setup action with Hard on one board when the learned coefficients are zero. The full suite collected before these tests were added and finished with 587 passed, 6 skipped and one Starlette deprecation warning.

No PC contact, library build, production games, release gate or installation. PC throughput, full-size fit, strength, power-loss recovery, fallback export on the PC and serving latency remain unverified. The model sees drafts chosen by Hard in training. The inexpensive draft continuations it scores in play can differ from real responses.
