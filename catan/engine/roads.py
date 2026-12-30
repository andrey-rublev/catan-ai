"""Incremental board indices and award resolution."""
from .board import Table
from .state import State


def holder(scores: list[int], incumbent: int | None, threshold: int) -> int | None:
    best = max(scores)
    if best < threshold:
        return None
    if incumbent is not None and scores[incumbent] == best:
        return incumbent
    return scores.index(best) if scores.count(best) == 1 else None


Graph = dict[int, list[tuple[int, int]]]


def _connect(graph: Graph, edge: int, ends: Table) -> None:
    u, v = ends[edge]
    bit = 1 << edge
    graph.setdefault(u, []).append((v, bit))
    graph.setdefault(v, []).append((u, bit))


def _length(graph: Graph, owners: list[int], player: int, ends: Table,
            added: int | None = None, previous: int = 0) -> int:
    # A maximal trail can end at an odd-degree or blocked vertex, or be
    # closed. Try one extra start per all-degree-two component (a cycle).
    def walk(v: int, used: int) -> int:
        if used and owners[v] not in (-1, player):
            return 0
        best = 0
        for w, bit in graph[v]:
            if not used & bit:
                length = 1 + walk(w, used | bit)
                if length > best:
                    best = length
        return best

    # If the new edge has a dead end, every improved trail must start
    # there (up to reversal). Closures, bridges and cuts use a full search.
    if added is not None:
        u, v = ends[added]
        if len(graph[u]) == 1 or owners[u] not in (-1, player):
            return max(previous, 1 + walk(v, 1 << added))
        if len(graph[v]) == 1 or owners[v] not in (-1, player):
            return max(previous, 1 + walk(u, 1 << added))

    best = 0
    for v, neighbors in graph.items():
        if len(neighbors) != 2 or owners[v] not in (-1, player):
            best = max(best, walk(v, 0))
    # Disconnected simple cycles have no odd vertices. A degree-two vertex
    # with two larger neighbors is always present at the minimum of a cycle.
    if len(graph) >= 6:
        for v, neighbors in graph.items():
            if len(neighbors) == 2 and v < neighbors[0][0] and v < neighbors[1][0]:
                best = max(best, walk(v, 0))
    return best


def longest_road_length(s: State, player: int) -> int:
    graph: Graph = {}
    for e, owner in enumerate(s.roads):
        if owner == player:
            _connect(graph, e, s.board.edge_vertices)
    return _length(graph, s.owners, player, s.board.edge_vertices)


class BoardIndex:
    """Derived from State on resume, maintained locally on each placement."""
    def __init__(self, s: State):
        seats = range(s.num_players)
        self.graphs: list[Graph] = [{} for _ in seats]
        self.frontiers: list[set[int]] = [set() for _ in seats]
        self.available = set(range(len(s.owners)))
        self.settlements: list[set[int]] = [set() for _ in seats]
        self.cities = [0] * s.num_players
        self.tile_players = [0] * len(s.board.tile_xy)
        self.production: list[list[tuple[int, int, int]]] = [[] for _ in range(13)]
        for v, p in enumerate(s.owners):
            if p != -1:
                self.settle(s, p, v)
                if s.buildings[v] == 2:
                    self.upgrade(p, v)
        for e, p in enumerate(s.roads):
            if p != -1:
                self.connect(s, p, e)

    def clone(self) -> "BoardIndex":
        other = BoardIndex.__new__(BoardIndex)
        other.graphs = [{v: near.copy() for v, near in graph.items()} for graph in self.graphs]
        other.frontiers = [edges.copy() for edges in self.frontiers]
        other.available = self.available.copy()
        other.settlements = [sites.copy() for sites in self.settlements]
        other.cities = self.cities.copy()
        other.tile_players = self.tile_players.copy()
        other.production = [claims.copy() for claims in self.production]
        return other

    def settle(self, s: State, p: int, v: int) -> None:
        links = s.board
        self.available.discard(v)
        self.available.difference_update(links.vertex_neighbors[v])
        self.settlements[p].add(v)
        for t in links.vertex_tiles[v]:
            self.tile_players[t] |= 1 << p
            if roll := links.numbers[t]:
                self.production[roll].append((t, v, p))
        for e in links.vertex_edges[v]:
            if s.roads[e] == -1:
                self.frontiers[p].add(e)
                # Opponents may still reach this edge from its far end.
                u = sum(links.edge_vertices[e]) - v
                for q, edges in enumerate(self.frontiers):
                    if q != p and e in edges and u not in self.graphs[q]:
                        edges.remove(e)

    def upgrade(self, p: int, v: int) -> None:
        self.settlements[p].remove(v)
        self.cities[p] += 1

    def connect(self, s: State, p: int, e: int) -> None:
        links = s.board
        _connect(self.graphs[p], e, links.edge_vertices)
        for edges in self.frontiers:
            edges.discard(e)
        for v in links.edge_vertices[e]:
            if s.owners[v] in (-1, p):
                for neighbor in links.vertex_edges[v]:
                    if s.roads[neighbor] == -1:
                        self.frontiers[p].add(neighbor)

    def update_roads(self, s: State, p: int, added: int | None = None) -> None:
        s.road_lengths[p] = _length(self.graphs[p], s.owners, p, s.board.edge_vertices, added, s.road_lengths[p])
        s.longest_road = holder(s.road_lengths, s.longest_road, 5)

    def won(self, s: State, p: int) -> bool:
        return (len(self.settlements[p]) + 2 * self.cities[p] + s.dev_cards[p][4]
                + 2 * (s.longest_road == p) + 2 * (s.largest_army == p)) >= 10
