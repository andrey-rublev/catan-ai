# Task 72 (name `luck_correction`): take the luck out of our matches

Read `AGENTS.md`, the Queue and the last Log lines in `tasks/ROADMAP.md`, `docs/release_gate.md`, `docs/regret_map.md`, `docs/settings_screen.md`, `docs/wide_offers.md` and
`docs/weak_spots.md` first.

## Where things stand (2026-12-28)
- Hard is `checkpoints/v11a-offers`. Nearly every idea since then missed its match by less than the match's own noise: 2,400 games leave about 1.8 points either way, 4,800 about 1.3.
  Real gains are now likely to be one point or less, so we cannot see them.
- Dice decide a lot: by quarter of dice luck, an older Hard won 34%, 46%, 59% and 76% of its games (`docs/weak_spots.md`).
- Nothing here has ever corrected a match for luck. In poker this is known as MIVAT and AIVAT.

## Goal
An estimate of a bot's win rate that is **still unbiased** but has much less variance than counting wins, and an honest measurement of how many games it saves. No new playing bot.

## Method, to be fixed in `docs/luck_correction.md` before the first measured game
1. At every chance event of a finished game, take a value function V of the state for the measured seat, and subtract V(what happened) minus the average of V over everything that
   could have happened, with its true chances. The corrected result is the win (0 or 1) minus the sum of those terms. Each term averages to zero whatever V is, so a poor V costs
   precision and never fairness.
2. Chance events: dice (11 totals), the stolen card, the bought development card. For the deck, average over the cards left with equal chances, given everything that has happened;
   check in `catan/engine` how the deck is dealt and that this is exactly right. Leave an event out if its true chances cannot be computed: that stays fair too.
3. V may see the full state, because it only scores a finished game and no bot ever reads it. Start from the installed value network, asked from the measured seat, and mind which positions
   it was trained on. One scale factor per kind of event (or a similarly small fit) may be chosen on separate games. Fit nothing on the games that are measured.
4. The board and seating are luck too. Pairing by board or a starting value with a known average may be added only if it stays unbiased; say why it does.
5. Also handle **one candidate against three champions**, the release gate's match, and **paired finishes from one position**, as in `docs/regret_map.md`.

## Measure
- **Fairness first.** On small games whose exact average can be computed, and on thousands of replayed chance events, show that the correction averages to zero. Then on real games between
  equal bots the corrected rate must agree with 25%.
- **Then what it saves:** the ratio of variances, corrected against plain wins, with boards resampled and an interval, on at least 600 games that played no part in any fitting. State it as
  "2,400 corrected games are worth N plain games", and give the extra time per game.
- **Worth adopting only if** the lower end of that interval is at least 1.5. Otherwise say so and stop.
- If it is adopted, write the exact change for the next match's rule: a corrected primary number with one look, the same 25% null, and the plain count reported beside it. Do not re-judge any old match.

## Rules
- You own only new files: `tools/luck_correction*.py`, `tests/luck_correction/`, `docs/luck_correction.md`. Edit no existing file, do not rebuild the library, and do not touch `catan/`, `web/`,
  `checkpoints/`, `packaging/` or `tasks/`. Another session is editing `web/` and `catan/server/`.
- Do not contact the PC and do not deploy to it.
- One bot per seat in every game, because v11a-offers remembers how each rival answered. The correction must never change a move, a die or a card: test that the game with it is the same game.
- Seeds: 2,900,000,000,000 up to 2,909,999,999,999 only, with separate parts for trying out, fitting and measuring. State every range you use.
- At most 5 worker processes on the laptop, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), and at most 4 hours of games in all. Long steps
  resume from files under `runs/luck_correction/`.
- Run the full test suite at the end in parallel parts, over **every** folder in `tests/` (the last run left one out). Do not commit or push.
- Finish with `docs/luck_correction.md`: the method, why it is fair, every number with its interval, and what is left.
