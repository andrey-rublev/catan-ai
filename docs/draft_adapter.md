# Task 64 · Serve a learned draft

## Gate after a qualifying match

Run only if `runs/next63/run/summary.json` has both `passed: true` and `outcome: release_gate`. Keep the [next63](next63.md) code fixed throughout training and the match. If the adapter was absent at launch, deploy it after that run finishes.

From the repository root in PowerShell, with v11a-both still champion, use the following command. If the champion changes, update only `$champion` and `$championSha` to the new release and its verified SHA-256. The candidate stays pinned to v11a-both. I chose 2,710,000,000,000 as a fresh gate seed.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$candidate = "checkpoints/v11a-both/best.pt"
$candidateSha = "f2c2111b012c27c475f9531e554aad3c5942ab93aa1195b0dd4d2f3a45f334d4"
$champion = $candidate
$championSha = $candidateSha
.venv\Scripts\python.exe -u -m catan.rl.release_gate --name next63-draft-gate --candidate $candidate --candidate-sha $candidateSha --champion $champion --champion-sha $championSha --draft runs/next63/run/match-model.json --seed 2710000000000 --workers 28
```

Repeat unchanged to resume. Read `runs/next63-draft-gate/result.json`. Only a passing release gate writes `best.pt` there. Installation is separate.

## Format and behavior

* `--draft` reads a JSON object with a `coefficients` array of exactly 40 finite floats in [features](../catan/rl/next63.py) order and original units. Use decimal numbers such as `0.0`. The gate records the vector in `rule.json` under `draft` and the whole file's SHA-256 under `hashes.draft`. Training metadata is covered by the hash. The gate does not verify the match outcome.
* The input trader must already have judged openings and a separate value network. The candidate's `search.draft_coefficients` replaces any prior vector. The control keeps its own model. The existing `search.draft` flag is independent. `--turns` updates the turn budget and `--values` can replace the value network. A draft model excludes `--settings`, `--opening`, `--judged` and `--sides`.
* Torch stores a tuple and the version 3 portable manifest stores an array. The two networks stay in the NPZ. Earlier Torch loaders reject the unknown search key and older portable loaders reject version 3. Checkpoints without the field retain their version 1 or 2 exports.
* The shared planner wraps its judged opener in `DraftOpener` exactly once. The vector changes settlement scoring. Road choices, subsequent search and negotiation use the existing algorithms.

## Local checks

With the thread settings above, run the focused tests and then the suite.

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/draft_adapter
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

All 13 focused tests passed. Torch, portable and the cached gate player each matched `tools.next63.bot` on all 48 setup actions across three boards starting at 2,711,000,000,000. The v7a-turns and v11a-both checkpoint copies and portable exports matched the originals byte for byte. A synthetic passing result tested saving, replacement and resume.

The single full run had 621 passes, 6 skips, a Starlette deprecation warning and one Playwright timeout tapping “Fit board” in `test_phone[360-740]`. That test passed alone on retry without changes.

The two-worker smoke completed six boards and two timing games in `runs/draft-adapter-smoke` from seed 2,712,000,000,000. It used v11a-both on both sides and the synthetic vector `[(-1)**i * (i + 1) / 100 for i in range(40)]` on the candidate. Smoke always returns `passed: false`. Under load the timing sample exceeded the 50 ms release limit at 327 ms trade and 614 ms build p95.

For one first settlement on seed 2,711,000,000,010, the portable bot took **1.346 s without** and **1.105 s with** the synthetic vector. Both chose action 95 and used 0.781 s of process CPU time each. These are single wall-clock observations under load, baseline first, excluding loading. They cannot establish a speed difference.

No PC contact, real fitted model, production gate or installation. Strength and latency on an idle pinned laptop core remain unverified.
