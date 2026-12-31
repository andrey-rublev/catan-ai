# Coach for a game on the screen

`/coach` (link on the start screen) watches a shared window with an online Catan game and shows the three best moves, everyone's chance to win and
the picked places on a small island. **It only looks.** It never clicks, types or connects to the game site. The user asked for it for games against
bots, or games where every player knows about it and agreed; the page asks for that before it starts, and the server refuses pictures without it.

## How it works

1. The page shares one window (`getDisplayMedia`), takes a picture several times a second and sends each changed one as plain pixels to Catan AI on the same computer.
2. `catan/table/screen.py` finds the island from the white number tiles: land, numbers, harbors, buildings, roads, robber, dice.
3. `catan/table/panels.py` reads the bank, each player's colour, cards, development cards, knights and turn, and the viewer's own cards.
   Figures are matched with twenty stored shapes. It is NumPy only, about 0.2 s a picture.
4. `catan/table/screen_coach.py` turns this into a table-mode position, and `advice.py` (Expert) judges it.
5. `catan/table/follow.py` compares each picture with those before it: whether the viewer has rolled since the turn began (new dice, or new cards,
   pieces or development cards), whether a 7 or a played knight still asks for the robber, and whether cards must be discarded. It also remembers
   the island, so a covered number does no harm. Buttons correct it, and they hold until the game moves on.
6. `catan/table/screen_log.py` reads a trade offer when it is the newest line of the game log. Words are told apart by their length. Offers of one
   kind for another go through the search; mixed ones are judged by the chance to win with and without the swap.
   The viewer's own offers are remembered for the turn, from the log or the **Nobody took it** button, and not suggested again. If the viewer's cards
   change just as an offer said, somebody took it and it is forgotten.
7. `catan/table/recall.py` carries the rivals' possible hands from look to look: a roll pays in public, what the bank gains or loses belongs to the
   player whose turn it is, and an offer shows cards. In 8 drawn games with trading, 19% of the rivals' cards were guessed wrong, instead of 36% from the counts alone.
8. A position is judged once it looks the same in two pictures. On another player's turn, the moves shown are for the viewer, as if it were their turn.

Pictures stay in memory for one reading. Nothing is saved or trained on. **Keep on top** shows the advice in a small window above the game.

## Over the game, on one screen

A web page cannot draw above other programs, so **Show it over my game** starts `catan/overlay` inside the app (Windows only, only from the same computer,
only with the same consent). It looks at the whole screen the mouse is on, without the browser's screen sharing.

- `windows.py` copies the screen into memory and shows pictures above other programs. The frames let every click through; the panel takes clicks but never
  becomes the active window. Both are left out of screen captures (`WDA_EXCLUDEFROMCAPTURE`), because the coach would otherwise read its own marks. So
  recordings and shared screens do not show the coach either, and the page says so.
- `guide.py` finds what belongs to a move: the six buttons under the board, the cards, the dice, and the place on the island. It puts the panel in a free
  area, and moves it only if something else needs that place. The player can drag it.
- `coach.py` follows the game like the page does. A frame disappears as soon as the position changes, or 1.5 s after the board can no longer be read.
  On another player's turn it shows a plan and no frames, unless the player clicks a move in the panel.
- **Accept and decline** are framed only if exactly one green and one red sign stand side by side on a light ground. No real picture of such an offer was
  available, so this is a guess from drawn ones. Otherwise the panel gives the advice and says that it marks no button.
- The button that rolls has not been seen either. The coach frames the dice.

`packaging/over_check.py` runs before every release on GitHub's Windows computer: it shows a drawn game on the real screen, checks that the coach reads it,
marks its move and stays out of its own pictures, and keeps a photograph with the run.

## What it cannot know

- **Which development cards the viewer holds.** The page asks. Until then they count as victory points. After that, a played card is taken away by itself,
  and the coach asks again after a purchase.
- **Whether the viewer rolled, if the coach starts in the middle of their turn.** The page asks. The same dice twice in a row are only noticed once somebody gets cards.
- **A building behind the robber.** The robber hides what makes a city. The coach remembers a city seen there before, and otherwise says it is unsure.
- Offers that the log does not show, or shows in other words. They can be entered by hand. The other maps are not supported, because Hard and Expert do not know them.

## Checked

- Three real screenshots. Two of them at 11 sizes from 1,280 to 2,560 pixels with three kinds of scaling: 60 of 66 can be judged, 3 are refused
  and 3 have a mistake (two swapped numbers, a missed harbor). Before 2026-12-30 it was 41, 8 and 17. No mistake above 1,700 pixels.
- A real offer in the log, at 8 sizes with three kinds of scaling: always right.
- 70 drawn screens of games between bots: 66 read without a mistake, and in the other 4 the robber hid a city and the coach said so.
- 12 whole drawn games (`tools/coach_games.py --first 9100 --games 12`), with one move in ten never shown: 34 of 3,150 looks had a mistake. In 29 a city was
  built behind the robber, which the page says it can't see. The other 5: the same dice twice in a row, a quick 7, and a discard. It asked whether the
  viewer had rolled in 15 of 779 looks at their own turn. The first run, before the fixes of version 1.1.2, had 53 mistakes in 1,630 looks with three moves in ten missed.
- 8 new drawn games with trading (`--first 9410` and `9420 --games 4 --trades`, version 1.3): 12 of 2,835 looks had a mistake, all after the same dice
  twice in a row.
- 192 drawn pictures of openings, at every step: all right, including whose turn it is and which settlement paid the first cards.
- In Edge, with a shared tab that shows a screenshot: a whole turn (before the roll, a 7, the robber, a normal move) and an offer, each about 2 s after the picture changed on a busy PC, the small window, desktop and phone width.
- **Not yet tried in a live game.** Unknown: white and purple pieces, the robber without its winter costume, and other window themes.

`tests/screen/` draws its own boards and panels. The project holds no pictures from other sites, and no names.
