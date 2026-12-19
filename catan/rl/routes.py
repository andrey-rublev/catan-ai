"""Score public road extensions by access to settlement sites and connected length."""
from catan.engine import PublicView
from .search import _income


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
