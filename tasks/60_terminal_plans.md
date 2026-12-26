# Task 60. Finish the finalists

Can playing out close races to the end improve on one-round whole-turn search?
Keep both checkpoint networks, tactics, openings and player trades. Change the
main phase. List up to 400 plans, keep 16 and halve on 12 paired worlds per
round. Normally use 48 more worlds for the final. When we have 6 points or
anyone shows 7, use 24 more one-round worlds and mix in 48 paired finishes
by HeuristicBots. Apply the existing lead and standard error hurdles to the
mixed differences. Only start the chosen plan and reconsider after each move.

Rules set before the first strength sample. All ranges are consecutive board
seeds, four players. Randomness for judging is separate from search.

* Laptop probe from 2640000000000, 48 v11a-turns fast self-play boards.
  At the first non-forced ordinary build decision per eligible turn, compare
  half weight on finishes to a value-only final (48 additional worlds)
  on the same shortlist. When first moves differ, judge both lines on 256
  fresh paired deals and dice to game over, no trades after branching.
  The single-move fallback leaves its continuation to HeuristicBot. Count
  unchanged first moves as zero. Report paired extra wins per board divided
  by four with a normal 95% interval across boards. Require positive mean
  for headroom, report uncertainty even if it includes zero. This is a
  mechanism check. It cannot establish strength against Hard.
* PC selection from 2641000000000, 256 self-play boards of the command-line
  champion. Same procedure, try finish weights 1/4, 1/2 and 3/4. Take the
  largest mean, ties to smaller weight. Stop unless its lower endpoint is
  positive. This interval is for screening after selection only.
* Independently screen that frozen choice against three champions, trades on,
  from 2642000000000, 300 boards x all four seats. Stop below 25.5% (306
  wins). Never pool with the match or switch settings after this check.
* Deciding match from 2650000000000, 1,200 boards x all four seats against
  three identical copies of the named checkpoint with the named turn budget.
  Require at least 26.5% (1,272/4,800) and two-sided 95% Wilson lower bound
  strictly above 25%. Draws count as non-wins. Report board uncertainty too.
* Smoke uses separate tiny batches starting at 2643000000000 with offsets
  0, 1000, 2000. Exercise all stages, never pass. Laptop timing estimates
  start at 2644000000000 against three heuristics, rotating seat. Each of
  trade and build p95 must be below 50 ms on one pinned laptop core at
  release. No automatic publication, gate or install.

## Timing amendment before PC selection or any Hard match

The original budget exceeded 50 ms on both laptop timings. Keep the
original probe and timing records. For the runnable candidate freeze 250
listed plans, 10 kept, 6 paired worlds per halving, and 24 additional
worlds in ordinary finals. Keep the late final unchanged (24 short + 48
finishes, control 48 short). This budget gave 32.0 and 43.5 ms in a
timing trial from 2644000003000. Repeat the same 48-board mechanism
check once from 2645000000000. Use 2644000004000 for a fresh timing
estimate. Selection, early stop, match, smoke and all their seeds stay
as written above.

## Final timing amendment before the second probe

The fresh 250-plan timing missed at 55.3 ms for builds. No strength
games used that setting. Use 200 plans, 8 kept, 4 worlds per round,
16 additional ordinary worlds. The late final takes 12 short worlds
and 32 finishes, with 24 short worlds for the value-only control.
This measured 27.6 and 40.0 ms from 2644000005000. Use this version
for the second probe (still 2645000000000), smoke and PC run. Reserve
2644000006000 for timing the final implementation. All other rules
stand. The PC screen tests the cost of this reduction against the
actual named champion.

## Smoke only

The first smoke took 132 seconds under load. Reserve 2643000010000
with the same offsets for the shorter smoke. Still use two boards per
stage. For the screen and match use one seat per board, covering all
four seats across the two stages. Smoke cannot pass. No changes to
selection, screen or match in production.
