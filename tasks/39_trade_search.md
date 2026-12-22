# Task 39: a Hard AI that negotiates with search (name `trade_search`)

Read AGENTS.md, tasks/ROADMAP.md, docs/trading.md, docs/rl_v5.md, docs/combined_search.md, docs/joint_search.md and the
code in `catan/rl/trading.py`, `catan/rl/search.py`, `catan/rl/rollout.py`, `catan/rl/league.py` and
`catan/bots/heuristic.py` first.

You run on the laptop (CPU only). You own new files `catan/rl/trade_search*.py`, `tests/trade_search/`,
`docs/trade_search.md` and output under `runs/trade-search-*`. You may add an opt-in setting to `catan/rl/trading.py`. Do
NOT edit anything else: not `catan/rl/v5*.py`, `v6*.py`, `v7*.py`, `catan/rl/portable.py`, `catan/server/`,
`catan/engine/`, `catan/bots/`, `web/`, `packaging/`, existing checkpoints, or files under `runs/` that you did not create.
The PC trains v7 from its own copy of the repo. Every existing preset, flag, checkpoint and test keeps its behaviour.

## Why
- The play app turns player trades on by default. There the Hard AI (`v3a-combined`) builds with search, but `TradeBot`
  hands every proposal, reply and confirmation to `HeuristicBot`: at most one even swap per turn, and acceptance by a
  build-proximity score. The strength people actually face has never been gated: the champion's 26.79% vs 3x v3a-search2
  and 50.25% vs heuristics were measured with trades off.
- Trading has measured value. In docs/trading.md a heuristic that was the only proposer won 31.3% against 26.1% for the
  control (1,000 games each).
- Without trades, six search variants in a row and three training runs landed within about 2 points of the champion.
  Negotiation is mostly unexplored.

## Step 1: baseline and diagnosis (cheap, do it first)
With `player_trades=True`, play the current `TradeBot(v3a-combined)` against 3 copies of itself, and against 3 heuristics.
Report per game: offers, acceptances, confirmed trades, who gains, and how often the bot ends its turn one card short of a
build. Report how often accepting or declining changes the search's own win estimate, and in which direction. Let this
decide which of the three decisions below matters most, and say so in the doc.

## Step 2: build the negotiator
Default plan. Change it if step 1 contradicts it, and explain why.
1. **Replies.** Accept when the estimated win chance after the exchange beats declining by a margin, using the existing
   rollouts or value network on paired random streams. Count what the proposer gains too: helping a rival who is about to
   win is a loss even when the cards look good.
2. **Proposals.** Shortlist a few offers that finish or nearly finish a build, estimate the chance that someone accepts from
   public evidence only, and propose when expected gain beats passing. Use the remaining proposals in the turn when an offer
   is declined. Consider offering before a build as well as before ending the turn.
3. **Confirmation.** Choose the accepter whose gain hurts us least, or cancel.

Use only the acting seat's public view plus its own hand. Never read hidden cards, and test this. Never draw from the game
RNG. Avoid offer spam: humans play against this bot, so keep offers per turn at or below the current average plus one, and
never repeat a declined offer in the same turn.

## Step 3: gate
- Candidate: v3a-combined weights and planner with the new negotiator. Opponents: 3x the current `TradeBot(v3a-combined)`.
  Trades on for everyone, all four seat rotations.
- Screen on seeds from 9,800,000,000. Freeze the choice on disk, then confirm **once** with at least 2400 games on seeds from
  9,850,000,000. Also play 2400 games vs 3 heuristics with trades on, for both the candidate and the current bot on the
  same seeds. Check that nobody has used these seeds before.
- Passing means: 95% Wilson lower bound above 25% vs the current bot, no more than 1 point worse than the current bot
  vs heuristics, trade-decision p95 under 50 ms, and no drop with trades off (the actions must be identical there).
- If it passes, save it as `checkpoints/v3a-trader/best.pt` through a script that never overwrites an existing checkpoint,
  and list exactly what the server and portable bot need in order to serve it. Do not wire it in yourself. If it fails,
  keep it behind its flag, report it honestly and name the next idea.
- Budget about 6 hours of laptop CPU in total. Use at most 6 workers.

## Done when
Tests in `tests/trade_search/` cover legality, hidden information, determinism, the offer limits and unchanged behaviour with
the setting off. Give test modules names that are unique in the whole repo. `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`
passes with plain default options. `docs/trade_search.md` has the baseline table, design, results with intervals, latency, and
what is unverified. End with a one-paragraph summary.
