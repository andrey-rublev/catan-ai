# Table mode

Tidehold follows a real, physical game and advises one player. Open it from the link under **Start game**, or at `/table`.

"Physical input like a chess engine" is read here as manual input, the way a chess analysis board works: enter a position or
each move by hand and get the best move and the win chances. Camera and microphone only save taps. Everything they do can be
done, undone and corrected by hand.

## Use it

```powershell
.venv\Scripts\python.exe -m pip install -e ".[table]"
.venv\Scripts\python.exe -m catan.server --open
```

The `table` extra is OpenCV, for the camera. Entering moves by hand needs nothing extra.

1. **Copy the island.** Pick a land, number or harbor and tap the tiles, or choose *Read a photo* and check the result. Tiles
   it is unsure about are listed.
2. **Name the players** in turn order, choose their piece colors, and mark who gets the advice.
3. **Start** a new game or enter one that is under way: pieces, robber, your cards, and how many cards the others hold.
4. **Follow the game.** Tap what happened. Undo and redo reach back to the start. The pencil in the log changes or removes any
   entry and works everything out again. *Count cards* repairs a hand that no longer matches the table.
5. **Advice** appears for the marked player: up to three moves with a reason, and everybody's win chances. *Done on the table*
   records the suggested move. The speaker button reads the best move aloud with a voice installed on the device, so the AI
   can play a seat while somebody moves its pieces. Mark that seat and enter its cards.

The AI only gets what the marked player may know: the public table and their own cards. Rivals' hands are shown as a range
that follows from counted cards.

### Camera and microphone

Turn them on with the camera button in the log. A red label stays on screen while either is on. **Everyone at the table should
agree first**, and the switches stay locked until somebody confirms that.

- Pictures and sound go to the computer that runs Tidehold, are used on the spot and are not saved. A switch saves them in
  `runs/table/media`, and the label then says so. Without that switch, heard words are left out of the saved game too.
- Put the camera where it sees all 19 tiles, from above at an angle steeper than about 40 degrees, and leave it there.
- What is clear and allowed by the rules is recorded. What is doubtful becomes one question. Impossible things are dropped.
- Hearing "eight" and seeing dice that show eight support each other. If they disagree, the dice win or you are asked.
- Whoever has the turn counts as the speaker, or tap a name. Voices are not identified.

**Phones.** Browsers allow a live camera and microphone only on `localhost` or a secure (https) page. Tidehold listens on
this computer only, and that should stay so. Three ways that keep it so:

- Use the laptop at the table with its webcam or a USB camera.
- Put a private https address in front of it with a tool you trust. With Tailscale on both devices that is
  `tailscale serve 8000`. This was not tried here. Everyone who can reach that address can also open the rest of Tidehold.
- Single photos work without https: *Read a photo* uses the phone's own camera app.

## How well it works

**All numbers below come from drawn tables and synthetic voices. They say nothing certain about a real table.** No photo or
recording of a real set was available.

"Familiar" photos use the fonts, colors and table surfaces of the training photos. "New" photos use ones that training never
saw. There are 500 of each, with slanted views, shadows, blur, hands and clutter.

| Camera, one single photo | familiar | new |
| --- | ---: | ---: |
| island found and lined up | 100% | 100% |
| terrain, using the known mix of tiles | 100% | 99.99% |
| number tokens, using the known mix | 99.7% | 99.2% |
| whole island exactly right (land and numbers) | 99.7% | 94.0% |
| harbors | 99.9% | 99.1% |
| robber | 99.2% | 99.6% |
| settlements and cities, right kind | 98.1% | 97.5% |
| roads found | 99.9% | 99.8% |
| color of a piece | 99.9% | 99.9% |
| empty places left empty | 99.9% | 99.9% |
| every visible piece right in one photo | 73% | 68% |
| total of two dice | 96.2% | 95.2% |

So a single photo is worth a glance before you start, and the app asks for one. While following a game it looks many times:

| Camera, whole drawn games in the "new" style | happened | recorded alone | after one tap | missed |
| --- | ---: | ---: | ---: | ---: |
| dice rolls | 208 | 88% | 9% | 2% |
| settlements | 138 | 100% | | |
| cities | 7 | 100% | | |
| roads | 190 | 100% | | |
| robber | 54 | 22% | 78% | |

Those are 16 games of 14 turns. Nothing wrong was recorded, and one question was needless. The rule for dice was tightened
after watching eight of these games; the other eight were new to it and gave 86% alone, 14% after a tap and none missed.

A robber move needs a tap to say who lost a card, so most of them cannot be recorded alone. One look takes about 0.1 to 0.3
seconds on a laptop without a graphics card.

| Microphone, 183 written lines spoken by synthetic voices | |
| --- | ---: |
| parser alone, right the first time on lines it was not built with | 97% |
| Windows recogniser, quiet room: moves understood | 47 of 136 |
| the same, counting only what it is confident about | 22 right, 6 wrong |
| the same with background noise | 8 right, 34 wrong |

**Speech is the weak part.** Windows' built-in recogniser is made for commands, not for talk at a table. For that reason it
never records a move alone: it only asks, or supports what the camera saw. The lines were written by the author of the parser
before the parser itself, so they are less independent than lines by somebody else would be.

`speech.py` also supports a Whisper model, which should do much better but was not measured, because the model has to be
downloaded first. Put `model.bin`, `config.json`, `tokenizer.json` and `vocabulary.txt` of `Systran/faster-whisper-base.en`
(MIT licence, 148 MB) in `data/table/speech` and install `faster-whisper`. It is then used automatically.

The tracker replayed 57 bot games with 27,768 events, and no legal move was refused. In 42 later positions of bot games, an
alternative beat the advised move by more than three points in 7%; in 9 setup positions it never did.

## What is missing

- Any test on a real set. Real tiles have detailed pictures, which the drawn ones only imitate roughly. Expect the first real
  photos to be read worse than the table above, and correct the island by hand if needed.
- A live camera on a phone was tried only as a phone-sized page in a desktop browser.
- Development cards and hands are never seen. They are entered by hand or heard.
- Expert's advice for two and three players.

## Measure it on your own set

Follow one real game with *Save photos and recordings* on, correct the log as you go, and then run:

```powershell
.venv\Scripts\python.exe -m catan.table.measure
```

It compares every saved photo and recording with the corrected log. To test loose photos against the table as it ended:

```powershell
.venv\Scripts\python.exe -m catan.table.measure runs/table/ID.json --photos my_folder
```

Useful things to photograph and record, about half an hour in all:

1. The empty island, from above and from each of the six sides at a slant: 7 photos.
2. The same island in daylight, under the evening lamp, and with a window reflecting on the tiles: 3 photos.
3. A finished game with many roads, settlements and cities in every color you own: 6 photos from different sides.
4. A hand reaching over the island, twice, and the robber on a tile with a number and on the desert: 4 photos.
5. Your dice beside the island, each number at least twice: 6 to 10 photos.
6. Two or three people reading twenty lines each at the table, such as "I rolled an eight", "two sheep for an ore?",
   "I'll build a road": with the microphone switch and saving on.

Do not use other people's photos from the web for training without checking the licence.

## How it is built

- `catan/table/tracker.py` applies typed events to a rules state in which rivals' cards are unknown, and `belief.py` keeps the
  possible hands with their probabilities. Every event has a source and a confidence.
- `catan/table/session.py` weighs reports from camera and microphone against the log and the rules, and asks when needed.
- `catan/table/advice.py` samples rivals' hands from the counted cards and lets Expert compare moves. Expert knows four-player
  tables only. Two and three players get Medium's advice, without win chances.
- `catan/table/talk.py` turns sentences into events. `speech.py` is the recogniser: Windows' own offline one, with a list of
  table sentences. Another recogniser needs one class with a `hear` method.
- `catan/table/vision/` finds the island with one small network, straightens it, reads every tile, corner and edge with a
  second and the dice, seen close up, with a third. `watch.py` reports a change only after several still looks agree, and a covered place says
  nothing. The networks run on OpenCV, without a GPU.
- `render.py` draws the training photos. `dataset.py`, `train.py` and `evaluate.py` make, train and measure. Install
  `.[table-train]` for those.
- `catan/server/table_api.py` serves it, `web/TableMode.tsx` and `web/TableSetup.tsx` show it.

```powershell
.venv\Scripts\python.exe -m catan.table.vision.dataset data/table/train --count 10000
.venv\Scripts\python.exe -m catan.table.vision.train reader data/table/train
.venv\Scripts\python.exe -m catan.table.vision.evaluate data/table/heldout
.venv\Scripts\python.exe -m tests.table.film --games 3 --heldout
```
