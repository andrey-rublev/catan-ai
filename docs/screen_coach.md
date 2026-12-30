# Coach for a game on the screen

`/coach` (link on the start screen) watches a shared window with an online Catan game and shows the three best moves, everyone's chance to win and
the picked places on a small island. **It only looks.** It never clicks, types or connects to the game site. The user asked for it for games against
bots, or games where every player knows about it and agreed; the page asks for that before it starts, and the server refuses pictures without it.

## How it works

1. The page shares one window (`getDisplayMedia`), takes a picture each second and sends its plain pixels to Catan AI on the same computer.
2. `catan/table/screen.py` finds the island from the white number tiles: land, numbers, harbors, buildings, roads, robber, dice.
3. `catan/table/panels.py` reads the bank, each player's colour, cards, development cards, knights and turn, and the viewer's own cards.
   Figures are matched with twenty stored shapes. It is NumPy only, about 0.2 s a picture.
4. `catan/table/screen_coach.py` turns this into a table-mode position, and `advice.py` (Expert) judges it. Every picture stands alone.
5. A position is judged once it looks the same in two pictures. On another player's turn, the moves shown are for the viewer, as if it were their turn.

Pictures stay in memory for one reading. Nothing is saved or trained on. **Keep on top** shows the advice in a small window above the game.

## What it cannot know

- **Which development cards the viewer holds.** The page asks. Until then they count as victory points.
- **Whether the robber must be moved or cards discarded.** Three buttons under the advice say so.
- **A building behind the robber.** The robber hides what makes a city. The coach remembers a city seen there before, and otherwise says it is unsure.
- Offers from other players are not read. The other maps are not supported, because Hard and Expert do not know them.

## Checked

- Three real screenshots: every tile, number, harbor, building, road, die, card count and turn right. The bank reads at the original size.
  Scaled copies work from 1,700 pixels wide, apart from the bank; narrower ones can fail.
- 70 drawn screens of games between bots: 66 read without a mistake, and in the other 4 the robber hid a city and the coach said so.
- 192 drawn pictures of openings, at every step: all right, including whose turn it is and which settlement paid the first cards.
- In Edge, with a shared tab that shows a screenshot: advice about 4 s after sharing, robber advice, the small window, desktop and phone width.
- **Not yet tried in a live game.** Unknown: white and purple pieces, the robber without its winter costume, and other window themes.

`tests/screen/` draws its own boards and panels. The project holds no pictures from other sites, and no names.
