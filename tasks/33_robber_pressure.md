# Task 33 - Robber pressure

Improve post-setup play of v3a-combined on the laptop CPU. Keep the opening,
weights, trade settings, and all existing search presets unchanged.

## Evidence before implementation

1,200 distinct champion games from 8,921,000,000 and 1,200 rotations
against heuristics from that same start produced 3,600 and 585 losing
champion seats. Those seats had 6,906 and 1,074 turns ending without
a purchase or placement after blocked production. Against champions
2,000 losing seats passed up a higher production block on the same victim,
1,045 rolled while blocked with a playable knight and 834 passed over
a safe theft from a higher visible scorer.

Rank by estimated net additional wins over 4,800 champion seats. On each
seat's first disagreement per category compare the actual move and one
legal alternative over six pairs of heuristic continuations with shared
future rolls. Include winning seats so the comparison charges lost wins.
Tile +3.33, blocked knight +2.17, victim +1.50, held knight -5.83,
plenty -18.83, monopoly -19.00, road routing -28.83, bank/port trade
-33.67, building timing -45.50. The top three standard errors are 6.23,
4.84 and 6.08 wins. Against heuristics the top three changes scored
-3.83, +0.50 and +2.50 over 1,200 seats. These noisy proxies warrant
a screen only. There is no evidence to reopen setup.

## Design and ownership

Add opt-in endgame modes. Preserve winning lines and urgent defensive
overrides. Among safe thefts from the chosen victim prefer strictly more
blocked production (dice pips times adjacent building levels). Separately,
replace a pre-roll choice to roll when blocked and a knight is legal, and
test targeting the highest visible rival if the chosen victim trails.
Use only the actor's public view and supplied legal moves. Compare tile,
unblock, victim, tile with unblock, and all three, in that tie order.

Own catan/rl/loss_replay.py, loss_analysis.py, robber_pressure.py,
pressure_audit.py and the opt-in dispatch in search.py, tests/robber_pressure/
and tests/next32/, this brief, docs/robber_pressure* and docs/next32.md.
Use new runs/next32-* directories. No changes to the teacher, portable
adapter, engine, bots, app, training runs or installed champion.

## Gate and acceptance

Screen each mode against three champions in all seats on 80 reused boards
from 8,921,000,000. Time 20 games starting at 8,921,000,320 after workers
exit. Select the most wins among modes under both latency limits, breaking
ties by order above. If none meet both limits, take the lowest maximum
ratio to the two limits. Freeze settings, source digest and screen results
to disk before one confirmation. No retuning on confirmation data.

Use 600 boards from 9,500,000,000 and four rotations per board in each
field. Draws count as non-wins. Publish via script to a new
checkpoints/v3a-robber-pressure/best.pt only if the two-sided 95% Wilson
lower bound against three champions exceeds 25%, the win rate against
three heuristics is at least 46%, and pinned serving p95 is below 50 ms
with first settlement p95 below 600 ms (20 games from 9,500,002,400).
Verify the weights and settings on reload. Test legality, public inputs,
compatibility, selection and publication. Run the full pytest suite.
Record the loss table, results, decision and next experiment even on failure.
