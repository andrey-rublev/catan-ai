# Table mode

Catan AI follows a real, physical game and advises one player. Open it from the link under **Start game**, or at `/table`.

"Physical input like a chess engine" is read here as manual input, the way a chess analysis board works: enter a position or
each move by hand and get the best move and the win chances. Camera and microphone only save taps. Everything they do can be
done, undone and corrected by hand.

## Use it

```powershell
.venv\Scripts\python.exe -m pip install -e ".[table]"
.venv\Scripts\python.exe -m catan.server --open
```

The `table` extra is OpenCV, for the camera. Entering moves by hand needs nothing extra.

For the microphone, also install a local Whisper speech model (MIT licence, 148 MB). Run this once in the folder the app is
started from. Without it, the app falls back to Windows' own recogniser, which understands little:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[table,table-speech]"
```

```powershell
.venv\Scripts\hf.exe download Systran/faster-whisper-base.en config.json tokenizer.json vocabulary.txt model.bin --revision 3d3d5dee26484f91867d81cb899cfcf72b96be6c --local-dir data/table/speech
```

The app itself never downloads anything, and speech is recognised on this computer. `data/` is not in git.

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

### Manual and Automatic

The switch above the island can be used at any moment, also in the middle of a turn. A typical game: let a photo or the camera
fill in the start, check it and fix what is wrong, then choose **Manual** and tap the moves.

| | Manual | Automatic |
| --- | --- | --- |
| Setup | tap the island | read a photo or a picture from the live camera, then fix it by tapping |
| Game | you enter every move | camera and microphone report moves, and you can still tap them in |

- **To Manual:** camera and microphone go off on every device at this table. Their open questions disappear, and pictures or
  words that were still being worked on are dropped. The game, its log, undo and redo stay as they are.
- **To Automatic:** the camera first compares the table with the log. Moves entered by hand count as known. Every difference
  is asked about or listed with *Correct the log* or *Add to the log*. Nothing that already lay there is recorded alone. The
  microphone cannot compare anything, so with the microphone alone, check the log yourself.
- **Tapping while Automatic is on:** enter a move before or after making it on the table. It is recorded once. For 15 seconds
  the camera waits for the piece, then it lists it as missing.
- **Taking a move back by hand** while its piece still stands on the table: the camera leaves it alone for a minute, then asks.
- The camera and microphone buttons beside the switch work one by one. Turning the last one off means Manual.
- Consent is asked once per game and is remembered when Catan AI restarts. A restarted table always opens in Manual.
- A new table opens in Automatic only if the live camera filled in the start and the switch still stands there. After a photo
  file it opens in Manual.

### Camera and microphone

A red label stays on screen while either is on, with a button that turns everything off. **Everyone at the table should agree
first**, and Automatic stays locked until somebody confirms that. The gear beside the switch has the settings.

- Pictures and sound go to the computer that runs Catan AI, are used on the spot and are not saved. A switch saves them in
  `runs/table/media`, and the label then says so. Without that switch, heard words are left out of the saved game too.
- Put the camera where it sees all 19 tiles, from above at an angle steeper than about 40 degrees, and leave it there.
- What is clear and allowed by the rules is recorded. What is doubtful becomes one question. Impossible things are dropped.
- Hearing "eight" and seeing dice that show eight support each other. If they disagree, the dice win or you are asked.
- Whoever has the turn counts as the speaker, or tap a name. Voices are not identified.

**Phones.** Browsers allow a live camera and microphone only on `localhost` or a secure (https) page. Catan AI listens on
this computer only, and that should stay so. Three ways that keep it so:

- Use the laptop at the table with its webcam or a USB camera.
- Put a private https address in front of it with a tool you trust. With Tailscale on both devices that is
  `tailscale serve 8000`. This was not tried here. Everyone who can reach that address can also open the rest of Catan AI.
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
| dice rolls | 252 | 90% | 8% | 2% |
| settlements | 170 | 99% | | 1% |
| cities | 10 | 100% | | |
| roads | 233 | 100% | | |
| robber | 64 | 19% | 81% | |

Those are 20 games of 12 to 14 turns. One wrong roll was recorded, and two questions were needless. An earlier run of 16 of
these games with other picture noise recorded nothing wrong, so expect a wrong roll now and then: the pencil in the log
corrects it. The rule for dice was tightened after watching eight of the games.

A robber move needs a tap to say who lost a card, so most of them cannot be recorded alone. One look takes about 0.1 to 0.3
seconds on a laptop without a graphics card.

| Microphone, 183 written lines spoken by synthetic voices | Windows | Whisper |
| --- | ---: | ---: |
| quiet room: moves understood, of 136 | 47 | **130** |
| background noise at 20 dB | 15 | **129** |
| background noise at 10 dB (loud) | 4 | **120** |
| wrong move heard: quiet, 20 dB, 10 dB | 57, 85, 52 | 4, 3, 7 |
| ordinary talk taken for a move, of 47: quiet, 20 dB, 10 dB | 28, 28, 14 | 0, 0, 0 |
| time for a phrase of a few seconds | under 0.1 s | about 0.7 s |

These count everything the recogniser returned. The app also drops what Windows is unsure about, which leaves 22 right and 6
wrong in a quiet room. Whisper's time is from this laptop (Core Ultra 7 258V, no graphics card) while little else ran, on 66
shorter development lines. With an AI run using most of the processor it took 1.5 to 4 seconds. The first start takes another
one or two seconds.

**Heard moves always ask first.** Whisper's few wrong moves ("four wheat" heard as "for wheat") score as high as its right ones,
so no level of confidence would make recording alone safe. A heard move can only support what the camera saw at the same time.
160 sounds without speech (dice, humming, shuffling, room noise) produced no move.

The settings were chosen on separate development lines, and the held-out lines were run once with them. The lines were written
by the author of the parser before the parser itself, so they are less independent than lines by somebody else would be. All
voices are synthetic and speak clearly, one at a time. Real people talking over each other will be understood less well. The
parser alone is right on 97% of these lines.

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
- `catan/server/table_api.py` holds the switch. It refuses sensors in Manual and drops reports that began before a switch.
  `web/TableSensors.tsx` is its screen side. `tests/table/test_switch.py` covers the cases above.
- The tracker remembers this turn's offers, so the advice doesn't repeat one that nobody took. While the marked player's own
  offer is open, it shows what to do if nobody takes it; while others play, a plan for the next turn (`advice.for_table`).
- `catan/table/advice.py` samples rivals' hands from the counted cards and lets Expert compare moves. Expert knows four-player
  tables only. Two and three players get Medium's advice, without win chances.
- `catan/table/talk.py` turns sentences into events. `speech.py` holds the recognisers: Whisper when its model is there, else
  Windows' own offline one with a list of table sentences. Another recogniser needs one class with a `hear` method.
- `catan/table/vision/` finds the island with one small network, straightens it, reads every tile, corner and edge with a
  second and the dice, seen close up, with a third. `watch.py` reports a change only after several still looks agree, trusts it alone only where it saw
  the place before the change, and lists what differs from the log. A covered place says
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
