"""Turn engine games into the events that a careful table would report."""
from catan.engine import Game, Phase, decode
from catan.engine.actions import bundle
from catan.table.events import Event


def cards(*pairs) -> list[int]:
    out = [0] * 5
    for r, n in pairs:
        out[r] += n
    return out


class Reporter:
    """Reports each engine move as the seat ``me`` would see it."""

    def __init__(self, game: Game, me: int):
        self.game, self.me = game, me
        self.lost = [[0] * 5 for _ in range(game.state.num_players)]

    def step(self, move: int) -> Event | None:
        s, p = self.game.state, self.game.current_player
        kind, a, b = decode(move)
        name = kind.name
        hands = [h.copy() for h in s.resources]
        devs = s.dev_cards[p].copy()
        offer = s.pending_offer
        self.game.step(move)
        if name == "ROLL":
            return Event(kind="roll", seat=p, total=s.dice_roll)
        if name == "END_TURN":
            return Event(kind="end", seat=p)
        if name.startswith("BUILD_"):
            return Event(kind=name[6:].lower(), seat=p, site=a)
        if name == "BUY_DEV":
            card = next(c for c in range(5) if s.dev_cards[p][c] > devs[c])
            return Event(kind="buy", seat=p, card=card if p == self.me else None)
        if name == "PLAY_KNIGHT":
            return Event(kind="knight", seat=p)
        if name == "PLAY_ROAD_BUILDING":
            return Event(kind="road_building", seat=p)
        if name == "PLAY_YEAR_OF_PLENTY":
            return Event(kind="plenty", seat=p, cards=cards((a, 1), *([(b, 1)] if b >= 0 else [])))
        if name == "PLAY_MONOPOLY":
            return Event(kind="monopoly", seat=p, resource=a,
                         amounts=[0 if q == p else hands[q][a] for q in range(s.num_players)])
        if name == "MOVE_ROBBER":
            card = None
            if b >= 0 and self.me in (p, b):
                card = next(r for r in range(5) if s.resources[b][r] < hands[b][r])
            return Event(kind="robber", seat=p, tile=a, victim=b, card=card)
        if name == "DISCARD":
            self.lost[p][a] += 1
            if s.pending_discards[p]:
                return None
            lost, self.lost[p] = self.lost[p], [0] * 5
            return Event(kind="discard", seat=p, cards=lost if p == self.me else None)
        if name == "TRADE":
            return Event(kind="bank", seat=p, give=cards((a, s.trade_rates[p][a])), take=cards((b, 1)))
        if name == "OFFER":
            return Event(kind="offer", seat=p, give=cards(bundle(a)), take=cards(bundle(b)))
        if name in ("ACCEPT", "DECLINE"):
            return Event(kind=name.lower(), seat=p)
        if name == "CONFIRM":
            _, give, take = decode(offer)
            return Event(kind="trade", seat=p, partner=a, give=cards(bundle(give)), take=cards(bundle(take)))
        return None  # A withdrawn offer.


def over(game: Game) -> bool:
    return game.state.phase == Phase.OVER
