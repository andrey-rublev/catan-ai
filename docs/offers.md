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

**Next:** bring it from 243 to 50 ms at the 95th percentile without losing the gain, then the release gate against v11a-both, so that Hard can use it.
About two thirds of the time is the value network, on roughly 1,900 positions per search for an offer; 1,200 of them only rank the exchanges by the best
turn after each. A faster version changes decisions, so it needs its own match, on new seeds.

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
```
Each step resumes. Results are in `runs/offers/`; the matches ran in frozen copies of the code, `runs/offers/frozen/` and
`runs/offers/frozen-guesses/`.
