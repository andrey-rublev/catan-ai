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
