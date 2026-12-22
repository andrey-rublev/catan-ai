"""Bounded same-turn finishes and public threats, before policy pruning."""
from random import Random

from catan.engine import Game, Phase, PublicView, actions as A, longest_road_length
from .search import determinize

MAX_DEPTH = 4
MAX_STEPS = 256


def _continuations(game: Game, moves: list[int], left: int) -> list[int]:
    """Keep plausible scoring routes. Only a placement or knight can finish."""
    s, p = game.state, game.current_player
    need = 10 - s.victory_points(p)
    army = (A.KNIGHT in moves and s.largest_army != p
            and s.knights[p] >= max(2, max(s.knights)))
    # A non-winning knight stops at a theft. In MAIN we can play it last.
    result = [A.KNIGHT] if army and need <= 2 else []
    if s.phase == Phase.PRE_ROLL:
        if A.ROAD_BUILDING in moves and left >= 2 and need <= 2:
            result.append(A.ROAD_BUILDING)
        return result

    # Even a bridge joining two chains cannot exceed the number of pieces.
    # A settlement can also split the incumbent's trail and transfer the award.
    roads = s.roads.count(p)
    road_bonus = s.longest_road != p and roads + left >= 5
    if need > left + 2 * road_bonus + army:
        return []
    builds, cards, trades, extensions = [], [], [], []
    for move in moves:
        if A.SETTLEMENT <= move < A.CITY:
            if left > 1 or need == 1 or (road_bonus and roads >= 5):
                builds.append(move)
        elif A.CITY <= move < A.DISCARD:
            if left > 1 or need == 1:
                builds.append(move)
        elif A.ROAD <= move < A.SETTLEMENT:
            if left > 1 or (road_bonus and need <= 2):
                extensions.append(move)
        elif left > 1:
            if move == A.ROAD_BUILDING or A.MONOPOLY <= move < A.TRADE or (
                    A.SINGLE_PLENTY <= move < A.ACTION_SPACE_SIZE):
                # Monopoly takes the public aggregate missing from bank and hand.
                cards.append(move)
            elif A.TRADE <= move < A.ROBBER:
                trades.append(move)
    return result + builds + cards + trades + extensions


def winning_line(view: PublicView, moves: list[int]) -> tuple[int, ...]:
    """Iterative deepening with one shared transition budget across depths."""
    if view.phase not in (Phase.MAIN, Phase.FREE_ROAD, Phase.PRE_ROLL) or view.my_vp < 7:
        return ()
    return _find_line(view, moves, MAX_DEPTH, MAX_STEPS)


def rollout_line(view: PublicView, moves: list[int], steps: int) -> tuple[int, ...]:
    """Short simulated turns. Avoid rebuilding worlds with no scoring route."""
    if view.my_vp < 7 or view.phase not in (Phase.MAIN, Phase.FREE_ROAD, Phase.PRE_ROLL):
        return ()
    if view.phase == Phase.PRE_ROLL and A.KNIGHT not in moves and A.ROAD_BUILDING not in moves:
        return ()
    if not any(A.KNIGHT <= m < A.DISCARD or A.MONOPOLY <= m < A.ROBBER
               or A.SINGLE_PLENTY <= m < A.ACTION_SPACE_SIZE for m in moves):
        return ()
    return _find_line(view, moves, 2, steps, short=True)


def _short_routes(game: Game, options: list[int], left: int) -> list[int]:
    """Reserve short budgets for roads that can bridge two existing trails."""
    s, p = game.state, game.current_player
    edges = {m - A.ROAD for m in options if A.ROAD <= m < A.SETTLEMENT}
    if not edges:
        return options
    target = max(5, max(s.road_lengths) + 1)
    if s.road_lengths[p] + 1 >= target:
        return options
    # An extension at a single end can add at most one. A bridge needs
    # existing roads at both ends, or two legal edges meeting in the gap.
    b = s.board
    network = {v for e, owner in enumerate(s.roads) if owner == p
               for v in b.edge_vertices[e] if s.owners[v] in (-1, p)}
    priority = set()
    for e in edges:
        a, z = b.edge_vertices[e]
        if a in network and z in network:
            priority.add(A.ROAD + e)
        elif left == 2 and (a in network or z in network):
            gap = z if a in network else a
            if any(f != e and f in edges for f in b.vertex_edges[gap]):
                priority.add(A.ROAD + e)
    if left == 1:
        return [m for m in options if m - A.ROAD not in edges or m in priority]
    return sorted(options, key=lambda m: m not in priority)


def _find_line(view: PublicView, moves: list[int], depth_limit: int,
               remaining: int, *, short: bool = False) -> tuple[int, ...]:
    world = determinize(view, Random(0))

    def visit(game: Game, legal: list[int], left: int) -> tuple[int, ...]:
        nonlocal remaining
        options = _continuations(game, legal, left)
        if short:
            options = _short_routes(game, options, left)
        for move in options:
            if not remaining:
                break
            remaining -= 1
            trial = game.clone()
            trial.step(move)
            if trial.winner == view.player:
                return (move,)
            if left > 1 and trial.state.phase in (Phase.FREE_ROAD, Phase.MAIN):
                tail = visit(trial, trial.legal_actions(), left - 1)
                if tail:
                    return (move, *tail)
        return ()

    for depth in range(1, depth_limit + 1):
        line = visit(world, moves, depth)
        if line or not remaining:
            return line
    return ()


def _block(view: PublicView, moves: list[int], rival: int) -> int | None:
    """Take away the award or occupy the only edge that would win it."""
    b = view.board
    if view.longest_road == rival:
        for move in moves:
            if A.SETTLEMENT <= move < A.CITY:
                vertex = move - A.SETTLEMENT
                if sum(view.roads[e] == rival for e in b.vertex_edges[vertex]) >= 2:
                    trial = determinize(view, Random(0))
                    trial.step(move)
                    if trial.state.longest_road != rival:
                        return move
        return None

    target = max(5, max(view.road_lengths) + 1)
    count = view.roads.count(rival)
    if count == 15 or count + 1 < target or view.resource_counts[rival] < 2:
        return None
    if not any(A.ROAD <= m < A.SETTLEMENT for m in moves):
        return None
    state = determinize(view, Random(0)).state
    threat = None
    for edge, owner in enumerate(view.roads):
        if owner != -1:
            continue
        if not any(view.owners[v] == rival or (view.owners[v] == -1 and any(
                view.roads[e] == rival for e in b.vertex_edges[v])) for v in b.edge_vertices[edge]):
            continue
        state.roads[edge] = rival
        length = longest_road_length(state, rival)
        state.roads[edge] = -1
        if length >= target:
            if threat is not None or A.ROAD + edge not in moves:
                return None
            threat = A.ROAD + edge
    return threat


def tactic(view: PublicView, moves: list[int], *, defend: bool = True,
           defense_vp: int = 8) -> int | None:
    if line := winning_line(view, moves):
        return line[0]
    if not defend or view.phase not in (Phase.MAIN, Phase.FREE_ROAD, Phase.ROBBER):
        return None
    rivals = [q for q, vp in enumerate(view.visible_vp) if q != view.player and vp >= defense_vp]
    if not rivals:
        return None
    rivals.sort(key=lambda q: (view.visible_vp[q], view.dev_counts[q],
                               view.resource_counts[q]), reverse=True)
    if view.phase == Phase.ROBBER:
        from .tree import _robber
        for q in rivals:
            thefts = [m for m in moves if A.decode(m).b == q]
            if thefts:
                return _robber(view, thefts)
        return None
    for q in rivals:
        block = _block(view, moves, q)
        if block is not None:
            return block
    return None
