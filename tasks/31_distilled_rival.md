# Task 31 — Distilled rival replies

Recover the opening benefit of Task 28 without recursively calling the
forecast. Aim for at least the previous net 37 wins on 600 boards while
bringing first-pick p95 back toward 294 ms. Promotion uses the gates below.

## Design

Generate four-champion setups with the CPU league weights on 640 training
boards from 8,930,000,000. Fit separate small NumPy regressions to relative
champion forecast scores for first and return settlements. Use the same
widened shortlist, draft scores, policy prior and public production and
port features. Compare top-1 and top-3 agreement to draft on 120 untouched
boards from 8,931,000,000. Replay return legality and exact matches on the
40 Task 28 diagnostic boards from 8,922,000,000.

Only rerank the top three first settlements in seats 0–2. Replay the same
paths with distilled intervening rivals, normal roads and a draft return.
Screen a 50% blend with the original scores, full replacement among these
finalists, and the blend plus Task 25 rollout_12 with samples=2. Preserve
every existing configuration and its RNG stream. Keep coefficients in
source so serving requires neither training data nor extra model files.

## Ownership

Own catan/rl/distilled*.py and the opt-in dispatch in search.py and
forecast.py, tests/distilled_rival/, tests/next30/, docs/distilled_rival*
and docs/next30.md, this brief, new runs/distilled-* outputs and only a
passing new checkpoints/v3a-distilled/. Leave the other agent's areas,
engine, bots, portable, v5/v6 and existing artifacts alone.

## Selection and acceptance

Screen all four seats on 80 reused boards from 8,921,000,000 against
three v3a-combined bots. Measure 20 games against heuristics from
8,921,000,320 on a pinned CPU, timing non-forced calls and the first
settlement separately. Prefer most wins among rows below both time limits,
breaking ties in listed order. If none qualify use the lowest maximum
ratio of p95 to limit. Write settings, screen and digests before confirmation.

Confirm one frozen policy once, 600 fresh boards from 9,300,000,000 in
each field, four seat rotations, no trades, draws count as non-wins.
Time 20 games from 9,300,002,400 as above. Publish by script into a new
directory only if the two-sided 95% Wilson lower bound against three
champions exceeds 25%, rate against three heuristics reaches 46%, overall
p95 is below 50 ms and first-settlement p95 is below 600 ms. Verify
source, settings and tensors. Report decisions, counts, timings, limitations
and next idea even on failure. Run the full pytest suite including portable
and v6. Follow the repository's orchestrator workflow for Git.
