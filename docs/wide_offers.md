# A wider offer search for Hard

## The value network in C
`net_values` in `catan/rl/native_rollout.c` computes the same win chances as `rollout.predict_values`. It works on six positions at a time with AVX2, starts from the
first position of a list and only adds what differs. Largest difference seen: 0.000003. On one laptop core a position takes 14-29 microseconds
instead of 33-183. `rollout.Leaves` uses it when the computer has AVX2, and otherwise works as before. So today's Hard plays the same but thinks faster:
its p95 on decisions where it could offer fell from 35 to 23 ms.

## The search
`WideOfferSearch` (trade search `offers3`, opt-in) spends that time on more turns, exchanges and offers than `offers2`:

| | limit | ranked | asked | tried | worlds |
|---|---|---|---|---|---|
| `offers2`, today's Hard | 24 | 40 | 8 | 3 | 5 |
| `offers3` | 60 | 160 | 16 | 5 | 6 |

`tools/offer_judge.py` lets Expert's network score each search's offers on the same decisions with 64 worlds. By that measure close relatives of `offers3` kept 53-74% of
Expert's lead over Hard. This only guided the settings: such numbers have failed to predict wins here before.

## Rules, fixed before the match
- The release gate's timer on 20 games: at most 45 ms p95 for offers and for builds. **Passed: 35.0 and 39.6 ms.**
- One match of this candidate against three v11a-offers: every seat has its own bot, trades on, 600 fresh boards x 4 seats, seeds from 2,871,000,000,000, one look at the end.
  It goes on to the release gate only at 636 wins of 2,400 (26.5%). No second candidate on these boards.

    .venv\\Scripts\\python.exe tools/wide_offers.py match

## Result: missed
**619 of 2,400 = 25.79%** (95% 24.1% to 27.6%), 17 wins short of 636. No bigger than luck allows for an equal player. Hard stays as it is, and `offers3` stays opt-in.
Hard keeps the compiled network, which makes it faster without changing its play.

The release gate's board player shared one bot between the three rivals, which made `offers2` rivals forget what they learned about each other. Fixed: each seat now has its own.
