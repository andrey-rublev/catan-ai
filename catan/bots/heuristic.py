"""Deterministic, one-decision policy over the current player's observation."""
from collections.abc import Sequence
from dataclasses import dataclass

from catan.engine import DESERT, GENERIC, Game, Phase, PublicView, bundle, decode
from catan.engine import actions as A
from catan.engine import ActionType as K

# Costs and production vectors are in Resource order.
Cost = tuple[int, ...]
CITY = (0, 0, 0, 2, 3)
SETTLEMENT = (1, 1, 1, 1, 0)
DEV = (0, 0, 1, 1, 1)
ROAD = (1, 1, 0, 0, 0)
UNKNOWN = 12.0  # what a hidden tile adds to the worth of a corner, see docs/custom_maps.md
PIPS = (0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1)


@dataclass(frozen=True, slots=True)
class HeuristicWeights:
    resource_value: tuple[float, ...] = (1.0, 1.0, 0.96, 1.24, 1.22)
    diversity: float = 0.7
    scarcity: float = 2.2
    generic_port: float = 2.4
    specific_port: float = 0.45
    road_discount: float = 0.62
    leader: float = 2.0
    steal: float = 6.0
    monopoly_minimum: int = 3


class _Position:
    """Compute production and expansion options once per relevant decision."""

    def __init__(self, view: PublicView, weights: HeuristicWeights) -> None:
        self.view = view
        self.weights = weights
        self.rates = view.trade_rates[view.player]
        self.income = [0] * 5
        self.settlements = self.cities = 0
        board = view.board
        for vertex, owner in enumerate(view.owners):
            if owner != view.player:
                continue
            level = view.buildings[vertex]
            self.settlements += level == 1
            self.cities += level == 2
            for tile in board.vertex_tiles[vertex]:
                r = board.resources[tile]
                if r != DESERT:
                    self.income[r] += level * PIPS[board.numbers[tile]]

    def site(self, vertex: int, *, upgrade: bool = False) -> float:
        board, w = self.view.board, self.weights
        production: dict[int, int] = {}
        for tile in board.vertex_tiles[vertex]:
            r = board.resources[tile]
            if r != DESERT:
                production[r] = production.get(r, 0) + PIPS[board.numbers[tile]]
        score = sum(pips * w.resource_value[r] + w.scarcity / (1 + self.income[r])
                    for r, pips in production.items())
        if upgrade:
            return score
        score += w.diversity * len(production)
        if board.fog:
            score += UNKNOWN * sum(t in board.fog for t in board.vertex_tiles[vertex])
        port = board.vertex_harbor[vertex]
        if port == GENERIC and max(self.rates) > 3:
            score += w.generic_port
        elif 0 <= port < GENERIC and self.rates[port] > 2:
            score += w.specific_port * (self.income[port] + production.get(port, 0))
        return score

    def vacant(self, v: int) -> bool:
        s = self.view
        return s.owners[v] == -1 and all(
            s.owners[u] == -1 for u in s.board.vertex_neighbors[v]
        )

    def connected(self, v: int) -> bool:
        s = self.view
        return any(s.roads[e] == s.player for e in s.board.vertex_edges[v])

    def road(self, edge: int) -> float:
        """Prefer a new build site, then look one more open edge ahead."""
        s = self.view
        board = s.board
        best = 0.0
        a, b = board.edge_vertices[edge]
        for start, end in ((a, b), (b, a)):
            if s.owners[start] != s.player and not (
                s.owners[start] == -1 and self.connected(start)
            ):
                continue
            if s.owners[end] != -1 or self.connected(end):
                continue
            score = self.site(end) if self.vacant(end) else 0.0
            for e, v in zip(board.vertex_edges[end], board.vertex_neighbors[end]):
                if e != edge and s.roads[e] == -1 and self.vacant(v) and not self.connected(v):
                    score = max(score, self.weights.road_discount * self.site(v))
            # Extend an existing chain when expansion values are close.
            degree = sum(s.roads[e] == s.player for e in board.vertex_edges[start])
            best = max(best, score + 0.5 * (degree == 1))
        return best

    def goals(self) -> list[Cost]:
        s = self.view
        goals = []
        if self.settlements and self.cities < 4:
            goals.append(CITY)
        if self.settlements < 5 and any(
            self.vacant(v) for e, owner in enumerate(s.roads) if owner == s.player
            for v in s.board.edge_vertices[e]
        ):
            goals.append(SETTLEMENT)
        if s.deck_size:
            goals.append(DEV)
        if s.roads.count(s.player) < 15:
            goals.append(ROAD)
        return goals

    def missing(self, cost: Cost) -> list[int]:
        return [r for r, n in enumerate(cost) for _ in range(n - self.view.resources[r])]

    def target(self, goals: list[Cost]) -> Cost:
        # Break ties by build priority. A road alone doesn't score a point.
        return min(goals, key=lambda c: len(self.missing(c)) + (c == ROAD), default=CITY)

    def trade(self, moves: list[int], cost: Cost) -> int | None:
        """Trade only if surplus can cover every missing card at public rates."""
        hand = self.view.resources
        need = self.missing(cost)
        if not need or any(need.count(r) > self.view.bank[r] for r in need):
            return None
        surplus = [(hand[r] - cost[r]) // self.rates[r] if hand[r] >= cost[r] else 0
                   for r in range(5)]
        if sum(surplus) < len(need):
            return None
        choices = [i for i in moves if surplus[decode(i).a] and decode(i).b in need]
        return min(choices, key=lambda i: (self.rates[decode(i).a],
                                           -self.income[decode(i).a],
                                           self.income[decode(i).b]), default=None)


def _leader(view: PublicView, seat: int) -> bool:
    scores = view.visible_vp
    return scores[seat] >= 8 or (scores[seat] == max(scores) > min(scores))


def _value(hand: Sequence[int], goals: list[Cost]) -> int:
    """Value affordable and nearly affordable builds in priority order."""
    total = 0
    for cost in goals:
        gap = sum(max(0, c - h) for c, h in zip(cost, hand))
        if gap <= 2:
            priority = 4 if cost in (CITY, SETTLEMENT) else 2 if cost == DEV else 1
            total += priority * (8, 3, 1)[gap]
    return total


def _reply(view: PublicView, moves: Sequence[int], weights: HeuristicWeights) -> int:
    if view.player == view.turn_player:
        partners = [i for i in moves if i >= A.CONFIRM and not _leader(view, i - A.CONFIRM)]
        return min(partners, key=lambda i: view.visible_vp[i - A.CONFIRM], default=A.CANCEL)
    if A.ACCEPT not in moves or _leader(view, view.turn_player):
        return A.DECLINE
    assert view.pending_offer is not None
    _, give, want = decode(view.pending_offer)
    receive, n = bundle(give)
    pay, price = bundle(want)
    if price > n:
        return A.DECLINE
    after = list(view.resources)
    after[receive] += n
    after[pay] -= price
    goals = _Position(view, weights).goals()
    return A.ACCEPT if _value(after, goals) > _value(view.resources, goals) else A.DECLINE


def _offer(pos: _Position, moves: Sequence[int], goals: list[Cost]) -> int | None:
    """Ask once, using surplus to finish a build. Only infer aggregate supply."""
    v = pos.view
    if v.offers or not any(q != v.player and count and not _leader(v, q)
                           for q, count in enumerate(v.resource_counts)):
        return None
    hand = v.resources
    for cost in goals:
        need = pos.missing(cost)
        if not 1 <= len(need) <= 2 or need[0] != need[-1]:
            continue
        r = need[0]
        if 19 - v.bank[r] - hand[r] < len(need):
            continue
        surplus = [j for j in range(5) if hand[j] - cost[j] >= len(need)]
        if not surplus:
            continue
        give = max(surplus, key=lambda j: (hand[j] - cost[j], pos.income[j]))
        offset = 5 * (len(need) - 1)
        offer = A.encode(A.Action(K.OFFER, give + offset, r + offset))
        if offer in moves:
            return offer
    return None


class HeuristicBot:
    name = "heuristic"

    def __init__(self, weights: HeuristicWeights = HeuristicWeights(), *,
                 trades: bool = True, propose: bool = True) -> None:
        self.weights = weights
        self.trades = trades
        self.propose = propose

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if len(legal_actions) == 1:
            return legal_actions[0]
        return self.choose(game.state.public_view(game.current_player), legal_actions)

    def choose(self, view: PublicView, legal_actions: Sequence[int]) -> int:
        """Snapshot-only entry point for callers that already encode a view."""
        if view.pending_offer is not None:
            if not self.trades:
                return A.CANCEL if view.player == view.turn_player else A.DECLINE
            return _reply(view, legal_actions, self.weights)
        moves: dict[K, list[int]] = {}
        for i in legal_actions:
            moves.setdefault(decode(i).kind, []).append(i)

        if view.phase == Phase.ROBBER:
            return max(legal_actions, key=lambda i: self._robber(view, i))
        if K.PLAY_KNIGHT in moves:
            blocked = any(view.owners[v] == view.player
                          for v in view.board.tile_vertices[view.robber])
            if blocked or view.largest_army != view.player:
                return moves[K.PLAY_KNIGHT][0]
        if K.ROLL in moves:
            return moves[K.ROLL][0]

        pos = _Position(view, self.weights)
        if view.phase == Phase.SETUP_SETTLEMENT:
            return max(legal_actions, key=lambda i: pos.site(decode(i).a))
        if view.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD):
            return max(legal_actions, key=lambda i: pos.road(decode(i).a))

        goals = pos.goals()
        if view.phase == Phase.DISCARD:
            cost = pos.target(goals)

            def expendable(i: int) -> tuple[int, int]:
                r = decode(i).a
                return view.resources[r] - cost[r], pos.income[r]

            return max(legal_actions, key=expendable)

        if K.PLAY_MONOPOLY in moves:
            # Conservation determines the aggregate outside our hand.
            def available(i: int) -> int:
                r = decode(i).a
                return 19 - view.bank[r] - view.resources[r]

            take = max(moves[K.PLAY_MONOPOLY], key=available)
            if available(take) >= self.weights.monopoly_minimum:
                return take

        if K.PLAY_ROAD_BUILDING in moves:
            return moves[K.PLAY_ROAD_BUILDING][0]

        for cost, kind in ((CITY, K.BUILD_CITY), (SETTLEMENT, K.BUILD_SETTLEMENT),
                           (DEV, K.BUY_DEV), (ROAD, K.BUILD_ROAD)):
            if kind == K.BUILD_ROAD and SETTLEMENT in goals:
                # Save the wood and brick for an already connected site.
                break
            if kind in moves:
                if kind == K.BUY_DEV:
                    return moves[kind][0]
                if kind == K.BUILD_ROAD:
                    return max(moves[kind], key=lambda i: pos.road(decode(i).a))
                return max(moves[kind], key=lambda i: pos.site(
                    decode(i).a, upgrade=kind == K.BUILD_CITY
                ))
            if cost not in goals:
                continue
            if K.PLAY_YEAR_OF_PLENTY in moves:
                missing = pos.missing(cost)
                if 1 <= len(missing) <= 2:
                    for i in moves[K.PLAY_YEAR_OF_PLENTY]:
                        pair = decode(i)[1:]
                        if all(pair.count(r) >= missing.count(r) for r in missing):
                            return i
            if K.TRADE in moves:
                trade = pos.trade(moves[K.TRADE], cost)
                if trade is not None:
                    return trade
        if self.trades and self.propose and K.OFFER in moves:
            offer = _offer(pos, moves[K.OFFER], goals)
            if offer is not None:
                return offer
        return moves[K.END_TURN][0]

    def _robber(self, view: PublicView, i: int) -> tuple[bool, float]:
        _, tile, victim = decode(i)
        vertices = view.board.tile_vertices[tile]
        safe = all(view.owners[v] != view.player for v in vertices)
        score = 0.0
        for v in vertices:
            owner = view.owners[v]
            if owner != -1 and owner != view.player:
                score += (PIPS[view.board.numbers[tile]] * view.buildings[v]
                          + self.weights.leader * view.visible_vp[owner])
        if victim != -1:
            score += self.weights.steal + self.weights.leader * view.visible_vp[victim]
        return safe, score
