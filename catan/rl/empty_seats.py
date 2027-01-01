"""Hard and Expert at tables of two and three.

Their networks and searches know four seats. Here the missing players take the last seats without pieces or cards, so they can
only roll and move the robber in imagined futures. The real game never contains them. Turns count in full rounds of four.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from catan.engine import Game, Phase, PublicView
from catan.engine.state import State

SEATS = 4


def _turn(turn: int, n: int) -> int:
    """The same round and seat at a table of four."""
    if turn < 1:
        return turn
    full, seat = divmod(turn - 1, n)
    return full * SEATS + seat + 1


def fill(state: State) -> State:
    """A copy with empty seats up to four. Every action ID means the same in both."""
    n, gone = state.num_players, SEATS - state.num_players
    s = state.clone()
    if not gone:
        return s
    s.num_players = SEATS
    s.resources += [[0] * 5 for _ in range(gone)]
    s.dev_cards += [[0] * 5 for _ in range(gone)]
    s.trade_rates += [[4] * 5 for _ in range(gone)]
    for name in ("knights", "road_lengths", "pending_discards"):
        getattr(s, name).extend([0] * gone)
    s.turn, s.max_turns = _turn(s.turn, n), s.max_turns * SEATS // n
    if s.setup_index >= n:  # The way back of the opening, which the last seat would begin.
        s.setup_index += 2 * gone
    if s.last_trade is not None:
        s.last_trade = s.last_trade._replace(turn=_turn(s.last_trade.turn, n))
    return s


def fill_view(v: PublicView) -> PublicView:
    """What the same player sees at the filled table."""
    n, gone = v.num_players, SEATS - v.num_players
    if not gone:
        return v
    zeros = (0,) * gone
    return replace(
        v, num_players=SEATS, turn=_turn(v.turn, n), max_turns=v.max_turns * SEATS // n,
        setup_index=v.setup_index + 2 * gone * (v.setup_index >= n), trade_rates=(*v.trade_rates, *((4,) * 5,) * gone),
        last_trade=v.last_trade and v.last_trade._replace(turn=_turn(v.last_trade.turn, n)),
        **{name: (*getattr(v, name), *zeros) for name in
           ("pending_discards", "resource_counts", "dev_counts", "knights", "road_lengths", "visible_vp")})


class EmptySeats:
    """A bot for four seats at a smaller table. ``opener`` places the first settlements and roads if given."""

    def __init__(self, bot: Any, opener: Any = None):
        self.bot, self.opener = bot, opener
        self.model = getattr(bot, "model", None)
        self.planner = getattr(getattr(bot, "v5", None) or bot, "planner", None)

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if self.opener is not None and game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            return self.opener.act(game, legal_actions)
        return self.bot.act(Game(fill(game.state)), legal_actions)
