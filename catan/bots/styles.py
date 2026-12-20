"""Stateless public-view opponents for training and matched evaluation."""
from collections.abc import Sequence

from catan.engine import ActionType as K, DevCard, Phase, PublicView, decode
from .heuristic import CITY, DEV, HeuristicBot, HeuristicWeights, _Position


class CityBot(HeuristicBot):
    name = "city"

    def __init__(self, *, trades: bool = True) -> None:
        super().__init__(HeuristicWeights(resource_value=(0.95, 0.95, 1.0, 1.45, 1.55)), trades=trades)

    def choose(self, view: PublicView, legal_actions: Sequence[int]) -> int:
        choice = super().choose(view, legal_actions)
        # Keep the last wheat and ore for a nearly affordable upgrade.
        if decode(choice).kind == K.BUY_DEV and view.my_vp < 9:
            pos = _Position(view, self.weights)
            if pos.settlements and pos.cities < 4 and len(pos.missing(CITY)) == 1:
                return next(i for i in legal_actions if decode(i).kind == K.END_TURN)
        return choice


class RoadBot(HeuristicBot):
    name = "road"

    def __init__(self, *, trades: bool = True) -> None:
        super().__init__(HeuristicWeights(resource_value=(1.2, 1.2, 1.0, 1.23, 1.12),
                                          road_discount=0.85), trades=trades)

    def choose(self, view: PublicView, legal_actions: Sequence[int]) -> int:
        choice = super().choose(view, legal_actions)
        # Keep extending through a vacant site while racing for the award.
        racing = view.longest_road != view.player and view.my_vp < 9
        kind = decode(choice).kind
        if kind != K.BUILD_ROAD and not (racing and kind == K.END_TURN):
            return choice
        roads = [i for i in legal_actions if decode(i).kind == K.BUILD_ROAD]
        if not roads or view.phase == Phase.SETUP_ROAD:
            return choice
        pos = _Position(view, self.weights)

        def score(i: int) -> float:
            edge = decode(i).a
            # Join or extend open ends instead of branching off the middle.
            tips = sum(
                sum(view.roads[e] == view.player for e in view.board.vertex_edges[v]) == 1
                for v in view.board.edge_vertices[edge] if view.owners[v] in (-1, view.player)
            )
            return pos.road(edge) + (10 if racing else 3) * tips

        return max(roads, key=score)


class ArmyBot(HeuristicBot):
    name = "army"

    def __init__(self, *, trades: bool = True) -> None:
        super().__init__(HeuristicWeights(resource_value=(0.95, 0.95, 1.1, 1.35, 1.3)), trades=trades)

    def choose(self, view: PublicView, legal_actions: Sequence[int]) -> int:
        # Resume normal building once we have enough knights to take the award.
        target = 3 if view.largest_army is None else view.knights[view.largest_army] + 1
        if (view.phase == Phase.MAIN and view.deck_size and view.my_vp < 9
                and view.largest_army != view.player
                and view.knights[view.player] + view.dev_cards[DevCard.KNIGHT] < target):
            trades = []
            for i in legal_actions:
                kind = decode(i).kind
                if kind == K.BUY_DEV:
                    return i
                if kind == K.TRADE:
                    trades.append(i)
            if trades:
                trade = _Position(view, self.weights).trade(trades, DEV)
                if trade is not None:
                    return trade
        return super().choose(view, legal_actions)


class PortBot(HeuristicBot):
    name = "port"

    def __init__(self, *, trades: bool = True) -> None:
        # Favor high output and discounted conversions over resource diversity.
        super().__init__(HeuristicWeights(diversity=0.6, scarcity=2.0, generic_port=4.0,
                                          specific_port=0.95, road_discount=0.8), trades=trades)


class RaiderBot(HeuristicBot):
    name = "raider"

    def choose(self, view: PublicView, legal_actions: Sequence[int]) -> int:
        if view.phase == Phase.ROBBER:
            def target(i: int) -> tuple[int, bool, float]:
                victim = decode(i).b
                points = view.visible_vp[victim] if victim != -1 else -1
                return points, *self._robber(view, i)

            return max(legal_actions, key=target)
        if view.phase in (Phase.PRE_ROLL, Phase.MAIN):
            for i in legal_actions:
                if decode(i).kind == K.PLAY_KNIGHT:
                    return i
        return super().choose(view, legal_actions)


STYLES = {bot.name: bot for bot in (CityBot, RoadBot, ArmyBot, PortBot, RaiderBot)}
