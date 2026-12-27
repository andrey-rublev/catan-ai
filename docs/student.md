# A fast copy of the value network for Hard's trade search

Expert's wide search for its own trade offers won 28.3% against three Hard AIs, but takes over 200 ms at the 95th percentile. Hard may take 50.
On one pinned laptop core with the laptop in light use, 395 decisions in which Expert could make an offer took 92 ms on average, and 72% of all its thinking time
went to the value network: 47 microseconds for each position, about 1,800 positions per decision. Listing turns and playing rollouts, both
compiled, took 6%.

So `tools/student.py` trains a small network to give the same answers on the same positions, about ten times faster. Today's Hard already uses a tiny network
(48 hidden units, 95 games of data) to choose which 40 positions the full network sees; this one is trained on many more boards and answers by itself.

## Rules, fixed before any student was trained on the full data
- **Data:** games between four v11a-offers, seeds from 2,870,000,000,000. At 12% of the decisions where an offer is possible, Expert's search is run as well
  and the value network's questions and answers are kept, about 2,000 positions a game in whole batches. Every tenth game is held out.
- **Sizes and search settings** are chosen by held-out error and time only, never by wins. The candidate must take at most 45 ms p95 for offers and for builds,
  by the release gate's timer on one idle pinned core. Without that there is no match.
- **One match:** one frozen candidate against three v11a-offers, one bot per seat, trades on, 600 fresh boards x 4 seats, seeds from 2,871,000,000,000. One look, at the end.
  It goes on to the release gate only at 636 wins (26.5%). No second candidate on these boards.
- Offline agreement with the big network has failed to predict wins here many times, so no such number counts as a success.

## Result: not needed, no match played
Two students (256 and 512 hidden units) learned from 2,000 games. On held-out games their win chances were 6.2 points off on average, within a list of offers they left
22% of the differences unexplained, and they picked the same best position 46% of the time. A search led by them kept only 17-37% of Expert's lead over Hard by
Expert's own measure (`tools/offer_judge.py`). Used only to choose which positions the big network sees, they did about as well as today's tiny ranker.
Computing the big network in C made it 2 to 6 times faster with the same answers, which solved the problem without a copy: see `docs/wide_offers.md`.
The match boards were not used here; `docs/wide_offers.md` uses them under the same rules.
