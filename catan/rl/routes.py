"""Score public road extensions by access to settlement sites and connected length."""
from collections import deque

from catan.engine import PublicView
from .search import _income


def distances(view: PublicView, start: int, *, blocked: int = -1) -> list[int]:
    """Number of unoccupied edges from start without crossing a rival site."""
    b = view.board
    dist = [55] * len(view.owners)
    dist[start] = 0
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for e, u in zip(b.vertex_edges[v], b.vertex_neighbors[v]):
            if (u != blocked and dist[u] == 55 and view.roads[e] == -1
                    and view.owners[u] in (-1, view.player)):
                dist[u] = dist[v] + 1
                queue.append(u)
    return dist


def connection(view: PublicView, moves: list[int]) -> tuple[int, bool]:
    """Compare exact trail gains and routes between separate road ends."""
    from catan.engine.roads import longest_road_length
    from .search import determinize
    from random import Random

    p, b = view.player, view.board
    if not view.roads.count(p):
        return extension(view, moves)
    state = determinize(view, Random(0)).state
    network = {v for e, owner in enumerate(view.roads) if owner == p
               for v in b.edge_vertices[e]}
    ends = {v for v in network if view.owners[v] in (-1, p)
            and sum(view.roads[e] == p for e in b.vertex_edges[v]) == 1}
    threshold = max(5, 1 + max(n for i, n in enumerate(view.road_lengths) if i != p))
    income = [sum(_income(view, v)[r] * view.buildings[v]
                  for v, owner in enumerate(view.owners) if owner == p) for r in range(5)]

    def site(v: int) -> float:
        if v in network or view.owners[v] != -1 or any(
                view.owners[u] != -1 for u in b.vertex_neighbors[v]):
            return 0.
        value = sum(w * n + 3 / (1 + income[r]) for r, (n, w) in enumerate(
            zip(_income(view, v), (1, 1, 1, 1.35, 1.4))) if n)
        port = b.vertex_harbor[v]
        if port == 5 and max(view.trade_rates[p]) == 4:
            value += 6
        if 0 <= port < 5 and view.trade_rates[p][port] != 2:
            value += 1.3 * income[port]
        return value

    def evaluate(move: int) -> tuple[float, bool]:
        e = move - 5
        a, z = b.edge_vertices[e]
        if a not in network and view.owners[a] != p:
            a, z = z, a
        state.roads[e] = p
        length = longest_road_length(state, p)
        state.roads[e] = -1
        gain = length >= threshold and view.longest_road != p
        quality = site(z)
        link = 0.
        if view.owners[z] in (-1, p):
            for edge, u in zip(b.vertex_edges[z], b.vertex_neighbors[z]):
                if edge != e and view.roads[edge] == -1:
                    quality = max(quality, .64 * site(u))
            if a in ends or view.setup_vertex == a:
                dist = distances(view, z, blocked=a)
                nearest = min((dist[v] for v in ends if v != a), default=55)
                link = max(0, 4 - nearest) * 3.5
        return quality + link + 5 * length + 50 * gain, gain

    scores = {m: evaluate(m) for m in moves if 5 <= m < 77}
    best = max(scores, key=scores.get)
    return best, scores[best][1]


def extension(view: PublicView, moves: list[int]) -> tuple[int, bool]:
    b, p = view.board, view.player
    own = {e for e, owner in enumerate(view.roads) if owner == p}
    network = {v for edge in own for v in b.edge_vertices[edge]}
    threshold = max(5, 1 + max(n for i, n in enumerate(view.road_lengths) if i != p))
    income = [0] * 5
    for v, owner in enumerate(view.owners):
        if owner == p:
            for r, n in enumerate(_income(view, v)):
                income[r] += n * view.buildings[v]

    def site(v: int) -> float:
        if view.owners[v] != -1 or v in network or any(
                view.owners[u] != -1 for u in b.vertex_neighbors[v]):
            return 0.
        score = sum(n * w + 3.5 / (1 + income[r])
                    for r, (n, w) in enumerate(zip(_income(view, v), (1, 1, 1, 1.35, 1.45))) if n)
        port = b.vertex_harbor[v]
        if port == 5 and max(view.trade_rates[p]) == 4:
            score += 5
        if 0 <= port < 5 and view.trade_rates[p][port] != 2:
            score += .95 * income[port]
        return score

    def length(v: int, used: set[int]) -> int:
        if view.owners[v] not in (-1, p):
            return 0
        return max((1 + length(u, used | {e}) for e, u in zip(b.vertex_edges[v], b.vertex_neighbors[v])
                    if e in own and e not in used), default=0)

    def score(move: int) -> tuple[float, bool]:
        edge = move - 5
        a, z = b.edge_vertices[edge]
        if a not in network and view.owners[a] != p:
            a, z = z, a
        chain = length(a, set()) + 1
        if z in network:
            # Disjoint arms can be joined. Existing loops may share edges.
            chain = min(len(own) + 1, chain + length(z, set()))
        gain = chain >= threshold and view.longest_road != p
        quality = site(z)
        if view.owners[z] in (-1, p):
            for e, u in zip(b.vertex_edges[z], b.vertex_neighbors[z]):
                if e != edge and view.roads[e] == -1:
                    quality = max(quality, .67 * site(u))
                    if u in network and u != a:
                        quality = max(quality, 6 + 2 * length(u, set()))
        return quality + 3 * chain + 25 * gain, gain

    scores = {move: score(move) for move in moves if 5 <= move < 77}
    best = max(scores, key=scores.get)
    return best, scores[best][1]
