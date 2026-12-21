# Task: access_mobile

Read `AGENTS.md`, `docs/ui.md`, `docs/coach_ui.md`, `docs/play_app.md`, `docs/portable_app.md` and `docs/game_feel.md`.
You own `web/`, `catan/server/`, `packaging/`, `tests/access_mobile/` and `docs/access_mobile.md` (plus
`docs/img/access_mobile/`). Do not edit anything under `catan/rl/`, `catan/engine/` or `catan/bots/`; use their public APIs
only. All existing tests (including `tests/game_feel/`, `tests/play_app/`, `tests/coach_ui/` and `tests/portable_app/`) must
pass, and `packaging/build.py --dry-run` must still work.

## Goal
The app is polished on a desktop with a mouse. Make a full game playable and pleasant with only a keyboard, with a screen
reader, with colour-vision deficiency, and on a phone held in portrait.

1. **Keyboard play:** every action in a game (placing settlements, roads and cities, moving the robber, choosing a steal
   victim, discarding, trading, playing development cards, ending the turn) can be done without a pointer. Board spots are
   reachable with arrow keys between neighbouring legal spots (roving tabindex, not hundreds of tab stops), with a clear focus
   ring and a short text label of what each spot is ("settlement spot: wheat 6, ore 8, brick 3"). Add a keyboard shortcuts
   sheet (`?`) and make shortcuts not fire while typing in a field.
2. **Screen reader:** a polite live region announces each turn event in plain words (rolls, production per player, builds,
   robber moves, steals, trades, awards, the winner), in the same order as the turn playback, without flooding during fast
   bot turns (batch per turn). Hand, scores, bank and the win-chance graph have text equivalents.
3. **Colour and contrast:** a colour-vision mode (Preferences: standard / colour-blind safe) that adds tile patterns or icons
   and a safe player palette, plus a high-contrast option and a text-size setting (100/115/130%). Check contrast meets WCAG AA
   in both themes.
4. **Phone layout:** at 390x844 and 360x740 portrait, the board fits, pinch-zoom and pan work on the board (pointer events, no
   page zoom hijacking), the action bar becomes a thumb-reachable bottom bar, panels (hand, coach, history, trade) open as
   bottom sheets, and touch targets are at least 44 px. No horizontal page scroll.
5. **Quality:** run axe-core (add it as a dev dependency only) on the lobby, a game in progress, the trade dialog and the recap,
   with zero serious or critical violations. Playwright review at 1440x900, 768x1024, 390x844 and 360x740, screenshots in
   `docs/img/access_mobile/`, no console errors. Animations must never steal focus. Rebuild the web bundle so the portable
   build picks it up; record bundle size before and after (keep growth under 15%).

Tests in `tests/access_mobile/` cover:
- Preferences round-trip for colour-vision mode, high contrast and text size.
- The server event data gives the announcer everything it needs (or a pure helper that turns a turn's events into the
  announced sentences, tested directly).
- A Playwright test (skip cleanly if browsers are missing) that plays a full opening placement and at least one normal turn
  using only the keyboard, and checks focus never lands on `body` after a bot turn.
- A Playwright axe-core run with zero serious or critical violations on the four screens above.
- A 390x844 Playwright check: no horizontal overflow, bottom bar visible, every visible button at least 44 px tall.
