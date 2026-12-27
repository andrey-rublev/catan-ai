# Better trade offers

Hard answers other players' offers with rollouts, but finds its own with fixed build priorities: at most one trade per turn, none while it
leads and few late in the game. `catan/rl/offers.py` (`OfferSearch`, which the app's Expert uses since 2026-12-26) instead values an exchange by the best
whole turn after it, whoever leads and as often as the rules allow.

## 1. What could it be worth? (`sees`)
The first version asks its real rivals before it offers. That is cheating, so it only shows the most this could be worth. The rule was
committed first: one `sees` against three v11a-both, 600 fresh boards x 4 seats, go on only at 27%.

**Passed**, 2026-12-26: 888 of 2,400 = **37.0%** (35.1 to 39.0%).

## 2. An honest version (`guesses`)
`ReplyModel` estimates who would accept. For each offer and rival it deals the hidden cards at random eight times and compares, from the rival's
side, the game with and without the exchange, which is how Hard decides on a reply. A logistic model turns that into a chance. It sees
only public information: swapping two hidden hands changes nothing (`tests/offers`).

It was fitted on 110,757 real replies from 240 separate games. On the 48 games held out:

| | log loss |
|---|---|
| the average rate (5.9% accept) | 0.223 |
| the chance of holding the cards | 0.197 |
| the model | **0.171** |

| predicted | accepted | replies |
|---|---|---|
| 2% | 2% | 16,322 |
| 7% | 9% | 2,503 |
| 14% | 16% | 1,794 |
| 28% | 26% | 1,067 |
| 48% | 49% | 292 |
| 70% | 58% | 144 |

An offer's value is the chance of each acceptance times what the exchange is worth with that partner.

In 12 counting games it made 30 offers and 3.6 trades per game, against Hard's 9 and 1.8. Its decisions took 476 ms p95 with six games
running at once, against 65 ms for Hard. The release gate allows 50 ms on one idle core, so it cannot be released at this speed.

The match rule was committed before its first game: one `guesses` against three v11a-both, 600 other boards x 4 seats, one look at the end.
It goes on to be made faster and to a release gate only at 26.5%.

**Also fixed before its result was read** (the match was at board 334 of 600, and only finished boards had been counted): Expert has no 50 ms limit and
currently wins no more than Hard. If `guesses` wins at least 26.5% with a 95% lower bound above 25%, the rule Expert has always had, Expert plays exactly
this bot when player trades are on.

**Passed**, 2026-12-26: 736 of 2,400 = **30.7%** (28.9 to 32.5%). Both rules are met. It keeps about half of what `sees` gained over an even 25%.

## 3. In the app
- With player trades on, Expert is Hard with `OfferSearch`, the bot of the match move for move (`tests/expert_level`). With them off it keeps its
  [longer whole-turn search](deep_turns.md), which won no more than Hard.
- It needs the compiled library. Without it Expert plays as Hard, and Players says so.
- On one pinned laptop core with nothing else running, its 271 decisions in three games took 69 ms on average, 243 ms at the 95th percentile and 421 ms
  at most. Hard's took 9, 32 and 67 ms. Opening settlements are left out.
- A win against Expert adds 28 rating points again, as before Hard caught up with it.

## 4. A version fast enough for Hard (`fast`)
Two thirds of the time was the value network, on roughly 1,900 positions per search for an offer. `FastOfferSearch` asks it far less:

- A small network (48 hidden units, `offer_rank.npz`, trained by `tools/offer_rank.py` on 1.26 million positions from 95 games) ranks where turns end,
  and the value network sees only the best 48 of about 1,100. On 20 held-out games the best 40 contained 68% of the best turns, and the best 80 contained 80%.
  The planner's own list of turns is cut to 64 in the same way. It then picks the same move in 96% of large decisions; with other random draws the full
  planner agrees with itself in 87%.
- After a refused offer nothing else has changed, so everything already worked out is used again.
- Offers are searched before the build is planned, which is not needed when an offer is made.
- Worlds are dealt, exchanged and played in one call to the compiled library. This made the same choice as the Python version in all 711 decisions
  compared, and serves Expert too.
- Fewer rollouts: 10 offers put to a reply model with 4 worlds, 4 compared with 5 worlds and 2 turns each.

Against three Medium bots on one idle laptop core, as the release gate times it, decisions with offers take 40 ms at the 95th percentile and builds 44 ms
(Hard 32 and 41, the match bot 197 and 191 under load). It makes 45 offers per game there, the match bot 55 and Hard 25. Without the compiled library
the mode trades as Hard did before.

**Rule, fixed before the first game:** no separate match. It goes straight to the release gate against v11a-both (`--offers`, 4,800 games from seed
2,730,000,000,000), which asks for a 95% lower bound above 25%, at most 24 fewer wins than v11a-both against heuristics on the same 600 boards, and both times
under 50 ms. One look, at the end. If it passes, it becomes Hard and Expert keeps the slower search.

**Missed**, 2026-12-26. It won clearly more against v11a-both, but failed both other conditions, so Hard stays v11a-both. Not to be rerun, timing included.

| | result | rule |
|---|---|---|
| against three v11a-both | 1,405 of 4,800 = **29.3%** (28.0 to 30.6%) | lower bound above 25%: met |
| against heuristics | 1,495 of 2,400, v11a-both 1,532 on the same boards: **37 fewer** | at most 24 fewer: not met |
| decisions with offers, p95 | 51.7 ms | under 50 ms: not met |
| builds, p95 | 60.7 ms | under 50 ms: not met |

- The 37 fewer wins have a 95% margin of 51 (by board), so this does not show that it is really worse against heuristics. It does not show that it is as good either.
- Another session ran tests on the laptop during the timing, so the times are probably too high. That does not change the verdict.

## 5. Does the reply model fit other rivals?
It was fitted on Hard's replies. `tools/offer_medium.py` asked three Medium bots instead, in 64 games of their own (29,021 replies, the last 16 games held out:
7,256 replies, 5.8% accepted).

| log loss on Medium's held-out replies | |
|---|---|
| the average rate | 0.223 |
| the chance of holding the cards | 0.202 |
| the model as released, fitted on Hard | 0.191 |
| the same model fitted on Medium | **0.178** |

The released model expects too much of Medium: where it says 48% and 72%, Medium accepts 27% and 40% (130 and 75 replies). That may cost wins against
heuristics, but no match has tested it. Expert uses the same model.

**Followed up in [offers2.md](offers2.md):** a reply model that adapts to each rival passed the release gate and is now Hard.

## 6. Is Expert still stronger than Hard?
Yes. Hard is v11a-offers since 2026-12-26 and searches for its own offers too. One Expert, as the app plays it with trades on, against three of them won
**679 of 2,400 = 28.3%** (26.5 to 30.1%) on 600 fresh boards (`tools/expert_adaptive.py`, 2026-12-27, seeds from 2,770,000,000,000, spent). The bar, fixed
before the first game, was 26.5% with a lower bound above 25%.

**Adapting to each rival did not help Expert.** `tools/expert_mixed.py` gave its slow search Hard's reply model, which learns from each rival's answers. It had to
win at least 26.5% with a lower bound above 25%, and more often than today's Expert. **Missed**, 2026-12-27: 639 of 2,400 = 26.6% (24.9 to 28.4%), seeds from
2,780,000,000,000, spent. Expert stays as it is. `SlowMixedSearch` remains as an opt-in and the match is not to be rerun.

## 7. Does Hard answer offers well?
Hard judges an offer on 6 dealt worlds and asks for extra gain when the owner profits too. `tools/reply_probe.py` judged 1,319 replies from 28 games of four Hard AIs
again on 192 other worlds, by Hard's own value network:

| rule | accepts | estimated win points per player and game | accepted at a loss |
|---|---|---|---|
| as played | 8.6% | 8.0 | 14.0% |
| 24 worlds, today's rule | 9.1% | 10.7 | 1.7% |
| 24 worlds, any gain above 0.3 points | 21.8% | **14.9** | 8.7% |
| 96 worlds, any gain above 0.3 points | 19.9% | 15.5 | 1.5% |
| knowing the judge's answer | 26.4% | 16.1 | 0% |

These are the network's own estimates and assume that every accepted offer is carried out, so the real gain must be smaller. Such estimates have been wrong here before
([side_moves.md](side_moves.md)). `FairReplySearch` is the third row. Its replies take 32 ms p95 on the laptop. The match rule is in `tools/fair_replies.py`, committed
before the first game: at least 26.5% of 2,400 games against three v11a-offers, seeds from 2,800,000,000,000, then the release gate.

**Missed**, 2026-12-27: 577 of 2,400 = 24.04% (Wilson 22.37% to 25.79%). Accepting more did not help, although the network expected almost twice the gain from it.
So a gain of the network's own estimate is not a reason to change the replies. Hard keeps its rule, and `FairReplySearch` stays opt-in. Not to be rerun.

## 8. Would counting cards help a Hard that trades this much?
No. `tools/seen_trades.py` let one v11a-offers see its rivals' resource hands in its rollouts, its offers and its guesses about who accepts, with a reply model
fitted again on 13,129 replies to a seeing bot. It had to win 27% of 2,400 games against three v11a-offers. **Missed**, 2026-12-27: 597 = 24.88%
(23.2 to 26.6%), seeds from 2,810,000,000,000, spent. v11a-both had won 26.58% the same way. Seeing the hands gives more than counting could, so counting is closed for good.
`sees` in section 1 won far more, but it knew the *answers*, not only the hands.

## 9. Would planning all three offers of a turn help?
Too little to test. Hard picks each offer as if it were its last, although a refusal usually leaves another. `tools/offer_order.py` compares that with the best
order of all the offers still allowed, over 30 games of four v11a-offers (seeds 2,850,000,100,000 to 2,850,000,100,029). The first offer would change 6.7 times per
player and game, but by the bot's own optimistic estimates that is worth only **0.65 +- 0.11 win points per game**. A match of 2,400 games has a standard error
of 0.9 points and asks for 1.5, so none was played and no playing bot was kept.

The same games show how rarely Hard agrees with itself: 28.6 offers and 2.6 deals per player and game.

## Limits
- The model learned how *Hard* replies. People may answer differently, and the match says nothing about that.
- It was fitted on positions where a random useful offer was made now and then, not on the ones `guesses` reaches itself.

## Run it
```powershell
.venv\Scripts\python.exe tools/offers.py collect
.venv\Scripts\python.exe tools/offers.py fit
.venv\Scripts\python.exe tools/offers.py count
.venv\Scripts\python.exe tools/offers.py match
.venv\Scripts\python.exe tools/offers.py time
.venv\Scripts\python.exe tools/offer_rank.py collect
.venv\Scripts\python.exe tools/offer_rank.py fit
```
Each step resumes. Results are in `runs/offers/`; the matches ran in frozen copies of the code, `runs/offers/frozen/` and
`runs/offers/frozen-guesses/`.
