# Task: game_feel

Read `AGENTS.md`, `docs/ui.md`, `docs/coach_ui.md`, `docs/play_app.md` and `docs/portable_app.md`. You own `web/`,
`catan/server/`, `packaging/`, `tests/game_feel/` and `docs/game_feel.md` (plus `docs/img/game_feel/`). Another agent is
editing `catan/rl/` search code in parallel. Do not edit anything under `catan/rl/` (including `portable.py`), `catan/engine/`
or `catan/bots/`. Use their public APIs only. All existing tests (including `tests/play_app/`, `tests/coach_ui/` and
`tests/portable_app/`) must pass, and `packaging/build.py --dry-run` must still work.

## Goal
The table is functional and polished but a game still feels static: things change without showing why. Make each turn
readable and satisfying, without slowing down a player who wants speed.

1. **Turn motion:** animate the dice roll, resources flowing from producing tiles to the players who earned them, new roads,
   settlements and cities landing, the robber moving, and cards changing hands in trades and steals. Prefer Anime.js (add it
   to `web/package.json`; it is small) or CSS/WAAPI; animate only transform and opacity, keep 60 fps, and keep bot turns
   readable (queue events so a fast bot turn plays back in order, with a total cap per turn).
2. **Speed and motion settings:** add "Animation: full / quick / off" to Preferences, default full, and honour
   `prefers-reduced-motion` (it maps to off unless the player picks otherwise). "Off" must leave the game exactly as it
   is today.
3. **Sound:** short original sounds made in code with the Web Audio API (no audio files from elsewhere): dice, build, trade,
   robber, your turn, win/lose. Off by default, with a volume control in Preferences. No sound before the first user gesture.
4. **Game recap:** at game end, a recap screen: final VP breakdown per player, resources earned per player, a dice-roll
   histogram against the expected 2d6 distribution, longest road / largest army moments, and the three biggest swings on the
   win-chance graph with links to replay those turns. Reuse the coach/history data the server already keeps; add server
   fields only where needed and keep the existing API backwards compatible.
5. **Quality:** Playwright review at 1440x900, 768x1024 and 390x844 (including mid-animation frames and the recap), screenshots
   in `docs/img/game_feel/`, no console errors, keyboard and ARIA support kept (animations must never steal focus; the recap is
   a proper dialog with focus management). Rebuild the web bundle so the portable build picks it up. Record bundle size before
   and after.

Tests in `tests/game_feel/` cover:
- The server event stream exposes what the animations need (production per player, trades, steals, robber moves) in order.
- The recap data endpoint or fields: VP breakdown sums to the final score, dice histogram counts match the game's rolls.
- Preferences round-trip for animation and sound settings.
- A Playwright smoke test (skip cleanly if browsers are missing) that plays a short bot game with animations "off" and
  "quick", and checks no console errors and that the recap dialog opens and can be closed by keyboard.
