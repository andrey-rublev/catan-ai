# Tidehold puzzles

Open **Puzzles** beside **New game** in the lobby. Choose **Play daily set** or a practice theme. Use the normal build buttons, trade sheet and island targets. Tab enters the island, arrows or Page Up and Page Down move between sites, and Enter or Space confirms. On a phone, tap a site and confirm with the gold button. A robber move can also prompt for a victim.

The answer panel compares your choice with the highest estimated win chance and another alternative. The gold 1 marks the best board location. **Show me** plays that move with the table's playback, motion and sound settings. **Try again** restores the original position. **All puzzles** returns to the picker.

## Progress

The calendar changes at midnight UTC. The date rotates one theme out, seeds the choice of one puzzle from each remaining theme and skips repeated boards or tied difficulty scores and sorts the five by increasing difficulty. Everyone with this pack gets the same five. Completing all five extends the daily streak, even with misses. Practice on a daily position also counts. A missed day resets the streak.

The first answer per position per UTC day updates accuracy and rating. Repeats are for practice. The solved total counts distinct correct first attempts. Rating starts at 1,000. With a bonus of difficulty divided by ten and rounded, a correct answer adds 10 plus the bonus and a miss costs 20 minus the bonus. The local profile is shared across browsers using the same server. The server atomically replaces `puzzle-progress.json` in its existing games directory. Solo game ratings and the public replay archive stay independent.

## How positions are chosen

Four Hard seats play from seeded engine states with player offers off and bank and port trading on. The generator loads the v3a-combined portable weights or the matching CPU checkpoint. It screens decisions using Hard's intended purchase, placement or tactical move and checks robber decisions separately.

For scoring, the generator expands the serving search's paired rollout to **every legal action**. It reconstructs plausible hidden hands and decks from the acting seat's observation, pairs dice streams across branches and uses the serving planner's fast continuation policy. After one round at the next main phase, the value network estimates that player's win chance. A finished branch contributes its actual outcome. No policy prior gets added to the percentages. The best estimate can therefore differ from the live bot's tactical or prior-weighted choice.

Three paired worlds screen out close decisions. The final mean over ten worlds must beat the runner-up by **more than 4 percentage points** after rounding. The smallest shipped lead is 4.096 points. These estimates have sampling error. They measure the model's preference and do not prove optimal play.

A game contributes at most one position per theme, separated by at least four turns. Final selection requires three or more legal actions for the chart and at least two of city, settlement and development card in build puzzles. Medium is deterministic on a fixed observation, so its exact find rate is either zero or one. Difficulty is 100 minus the margin in percentage points capped at 50, minus 25 if Medium finds the move. Easy is below 60, Medium below 75 and Hard starts at 75.

| Theme | Count | Explanation |
| --- | ---: | --- |
| Opening placement | 30 | Pips, expected income per 36 rolls and producing numbers |
| Robber and steal | 20 | Victim's visible VP and production denied per roll without blocking your own sites |
| Build or buy | 15 | A city or settlement competes with buying a card, with income and VP shown |
| Longest road | 30 | Route length before and after, rival length or the award |
| Bank and ports | 30 | The exact exchange and a purchase it unlocks, including 16 bank and 14 port trades |
| Endgame | 28 | A guaranteed one-move win with the VP change |
| **Total** | **153** | |

## Build and serve

Use the [repository environment](ui.md). The shipped pack runs without a model or torch. With the repository's v3a-combined export installed, run a small example or reproduce the pack from the root. The second command covers 552 consecutive board seeds and six additional boards selected for robber decisions. The limit caps candidates per theme before final curation. Workers return games in seed order.

```powershell
.venv\Scripts\python.exe -m catan.server.puzzles build --games 2 --seed 7331 --out sample.json
.venv\Scripts\python.exe -m catan.server.puzzles build --games 552 --seed 7331 --extra-seeds 9017 9044 9047 9078 9080 9144 --workers 5 --limit 30 --out catan/server/puzzles.json
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server
```

Restart the server after replacing the pack. Each record stores its seed and full move prefix as a replayable state, legal action IDs, best ID, per-action estimates, sample count, margin, Medium result, difficulty, theme and explanation. The portable build includes the 165,314-byte pack as server data. Serving uses the engine and existing seat snapshot format. The browser only receives the position it needs.

| Request | Result |
| --- | --- |
| `GET /api/puzzles/themes` | Theme names and practice IDs |
| `GET /api/puzzles/daily` | UTC date, ordered IDs and local progress |
| `GET /api/puzzles/{id}` | Question, theme, difficulty, board and acting seat's hand and legal moves |
| `POST /api/puzzles/{id}/answer` with `{"action":77}` | Correctness, best ID, chances, explanation, updated progress and the best move's playback frame |
| `GET /api/profile` | Existing game results plus puzzle statistics after the first attempt |

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe packaging/build.py --dry-run
$env:PUZZLES_REVIEW = "1"
.venv\Scripts\python.exe -m pytest -q tests/puzzles
```

Chromium reported no console errors. Axe found zero serious or critical violations before and after the reveal at all four sizes in standard, colour-blind, high-contrast and combined modes. The practice test submitted the correct move and played the result in every theme. All 153 records loaded and stepped with torch unavailable. The packaging dry run listed the pack under `server_data`.

The review uses Playwright Chromium and axe-core from the existing web development dependencies. The browser tests skip if Chromium is missing. Review mode captures all four viewport sizes and checks both settings independently and together. High contrast uses 130% text. Question and answer focus supply the spoken question, verdict, best move and explanation. Physical phones and human screen-reader listening tests remain unverified.

| Screen | 1440 × 900 | 768 × 1024 | 390 × 844 | 360 × 740 |
| --- | --- | --- | --- | --- |
| Picker | [View](img/puzzles/menu-1440.jpg) | [View](img/puzzles/menu-768.jpg) | [View](img/puzzles/menu-390.jpg) | [View](img/puzzles/menu-360.jpg) |
| Question | [View](img/puzzles/question-1440.jpg) | [View](img/puzzles/question-768.jpg) | [View](img/puzzles/question-390.jpg) | [View](img/puzzles/question-360.jpg) |
| Reveal | [View](img/puzzles/reveal-1440.jpg) | [View](img/puzzles/reveal-768.jpg) | [View](img/puzzles/reveal-390.jpg) | [View](img/puzzles/reveal-360.jpg) |
| Colour-blind question | [View](img/puzzles/palette-question-1440.jpg) | [View](img/puzzles/palette-question-768.jpg) | [View](img/puzzles/palette-question-390.jpg) | [View](img/puzzles/palette-question-360.jpg) |
| Colour-blind reveal | [View](img/puzzles/palette-reveal-1440.jpg) | [View](img/puzzles/palette-reveal-768.jpg) | [View](img/puzzles/palette-reveal-390.jpg) | [View](img/puzzles/palette-reveal-360.jpg) |
| High contrast question | [View](img/puzzles/contrast-question-1440.jpg) | [View](img/puzzles/contrast-question-768.jpg) | [View](img/puzzles/contrast-question-390.jpg) | [View](img/puzzles/contrast-question-360.jpg) |
| High contrast reveal | [View](img/puzzles/contrast-reveal-1440.jpg) | [View](img/puzzles/contrast-reveal-768.jpg) | [View](img/puzzles/contrast-reveal-390.jpg) | [View](img/puzzles/contrast-reveal-360.jpg) |
| Both settings, question | [View](img/puzzles/contrast-palette-question-1440.jpg) | [View](img/puzzles/contrast-palette-question-768.jpg) | [View](img/puzzles/contrast-palette-question-390.jpg) | [View](img/puzzles/contrast-palette-question-360.jpg) |
| Both settings, reveal | [View](img/puzzles/contrast-palette-reveal-1440.jpg) | [View](img/puzzles/contrast-palette-reveal-768.jpg) | [View](img/puzzles/contrast-palette-reveal-390.jpg) | [View](img/puzzles/contrast-palette-reveal-360.jpg) |

See **Show me** after a [robber steal](img/puzzles/robber-played.jpg), [trade](img/puzzles/trade-played.jpg) and [winning road](img/puzzles/endgame-played.jpg).

| Uncompressed production assets in bytes | Before | After |
| --- | ---: | ---: |
| Main JavaScript | 316,253 | 324,482 |
| Main CSS | 43,652 | 47,212 |
| All JS and CSS including bridge | 372,876 | 384,665 |

The browser bundle grew 3.16%. Fonts and static art are unchanged. The puzzle JSON stays outside the browser bundle.
