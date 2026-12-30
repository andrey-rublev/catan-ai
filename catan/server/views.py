"""The public wire format is deliberately allowlisted, including spectator data."""
from typing import Any

from catan.engine import MAX_OFFERS, Board, Game, PublicView, bundle, decode

RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
LABELS = {
    "ROLL": "Roll dice", "END_TURN": "End turn", "BUY_DEV": "Buy development card",
    "PLAY_KNIGHT": "Play Knight", "PLAY_ROAD_BUILDING": "Play Road Building",
    "BUILD_SETTLEMENT": "Build settlement", "BUILD_CITY": "Build city",
    "BUILD_ROAD": "Build road", "PLAY_MONOPOLY": "Monopoly",
    "PLAY_YEAR_OF_PLENTY": "Year of Plenty", "TRADE": "Trade", "DISCARD": "Discard",
    "MOVE_ROBBER": "Move robber",
    "OFFER": "Offer", "ACCEPT": "Accept", "DECLINE": "Decline",
    "CANCEL": "Cancel offer", "CONFIRM": "Trade with",
}
PLAYED = ("KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
PUBLIC = (
    "current_player", "turn_player", "winner", "turn", "dice_roll", "free_roads",
    "pending_discards", "robber", "owners", "buildings", "roads", "bank", "trade_rates",
    "knights", "road_lengths", "longest_road", "largest_army", "resource_counts",
    "dev_counts", "deck_size", "visible_vp", "setup_index",
)
PRIVATE = ("resources", "dev_cards", "bought_this_turn", "my_vp")


def board_data(board: Board) -> dict[str, Any]:
    return {k: getattr(board, k) for k in (
        "tile_xy", "vertex_xy", "edge_vertices", "harbor_edges", "harbors",
        "resources", "numbers", "vertex_tiles", "fog", "name",
    )}


def _cards(code: int) -> str:
    resource, count = bundle(code)
    return f"{count} {RESOURCES[resource]}"


def action_data(i: int, view: PublicView) -> dict[str, Any]:
    kind, a, b = decode(i)
    name = kind.name
    label = LABELS[name]
    if name == "OFFER":
        label += f" {_cards(a)} for {_cards(b)}"
    elif name == "CONFIRM":
        label += f" seat {a+1}"
    elif name == "TRADE":
        label += f" {view.trade_rates[view.player][a]} {RESOURCES[a]} for 1 {RESOURCES[b]}"
    elif name == "MOVE_ROBBER":
        label += f" to tile {a+1}" + (f" and steal from seat {b+1}" if b >= 0 else "")
    elif name.startswith("BUILD_"):
        label += f" at {'edge' if name == 'BUILD_ROAD' else 'site'} {a+1}"
    elif a >= 0:
        label += f" {RESOURCES[a]}" + (f" + {RESOURCES[b]}" if b >= 0 else "")
    return dict(id=i, kind=name, a=a, b=b, label=label)


def found(before: PublicView, after: PublicView) -> list[int]:
    """The hidden tiles that this move turned over."""
    return [t for t in before.board.fog if t not in after.board.fog]


def turn_events(move: int, before: PublicView, after: PublicView) -> list[dict[str, Any]]:
    """Ordered public effects of one revision. Never infer a stolen card's face."""
    kind, a, b = decode(move)
    p = before.current_player
    events: list[dict[str, Any]] = []
    # What the bank really paid out, which accounts for shortages.
    paid = [x - y for x, y in zip(before.bank, after.bank)]
    if kind.name == "ROLL":
        events.append(dict(kind="dice", total=after.dice_roll))
        # Partial payouts to a sole claimant count too. Group adjacent sites belonging to the same seat.
        for tile, number in enumerate(before.board.numbers):
            if number != after.dice_roll or tile == before.robber:
                continue
            resource = before.board.resources[tile]
            claims: dict[int, int] = {}
            for v in before.board.tile_vertices[tile]:
                owner = before.owners[v]
                if owner >= 0:
                    claims[owner] = claims.get(owner, 0) + before.buildings[v]
            for owner, amount in claims.items():
                count = min(amount, paid[resource])
                if count:
                    events.append(dict(kind="production", tile=tile, player=owner,
                                       resource=resource, count=count))
                    paid[resource] -= count
    elif kind.name.startswith("BUILD_"):
        events.append(dict(kind="build", piece=kind.name[6:].lower(), site=a, player=p))
        if kind.name == "BUILD_ROAD" and before.phase.name == "MAIN":
            paid[0], paid[1] = paid[0] + 1, paid[1] + 1  # what the road cost
        for tile in found(before, after):
            resource = after.board.resources[tile]
            events.append(dict(kind="reveal", tile=tile, resource=resource, number=after.board.numbers[tile]))
            if kind.name == "BUILD_ROAD" and resource >= 0 and paid[resource] > 0:
                events.append(dict(kind="production", tile=tile, player=p, resource=resource, count=1))
                paid[resource] -= 1
        if before.phase.name == "SETUP_SETTLEMENT":  # The second one brings the first cards.
            for tile in after.board.vertex_tiles[a]:
                resource = after.board.resources[tile]
                if resource >= 0 and paid[resource] > 0:
                    events.append(dict(kind="production", tile=tile, player=p, resource=resource, count=1))
                    paid[resource] -= 1
    elif kind.name == "BUY_DEV":
        events.append(dict(kind="buy", player=p))
    elif kind.name == "DISCARD":  # Which card it was stays hidden.
        events.append(dict(kind="discard", player=p))
    elif kind.name == "MOVE_ROBBER":
        events.append(dict(kind="robber", origin=before.robber, tile=a))
        if b >= 0:
            events.append(dict(kind="steal", source=b, player=p, count=1))
    elif kind.name.startswith("PLAY_"):
        events.append(dict(kind="play", card=PLAYED.index(kind.name[5:]), player=p))
    if kind.name == "PLAY_YEAR_OF_PLENTY":
        events += [dict(kind="gain", player=p, resource=r, count=n) for r, n in enumerate(paid) if n > 0]
    elif kind.name == "PLAY_MONOPOLY":
        for source, (old, new) in enumerate(zip(before.resource_counts, after.resource_counts)):
            if old > new:
                events.append(dict(kind="steal", source=source, player=p, count=old-new))
    elif kind.name in ("TRADE", "CONFIRM"):
        if kind.name == "CONFIRM":
            assert before.pending_offer is not None
            _, give, take = decode(before.pending_offer)
            partner, offered, received = a, bundle(give), bundle(take)
        else:
            partner, offered, received = None, (a, before.trade_rates[p][a]), (b, 1)
        events.append(dict(kind="trade", player=p, partner=partner,
                           give=list(offered), take=list(received)))
    return events


def snapshot(game: Game, seat: int | None) -> dict[str, Any]:
    view = game.state.public_view(seat if seat is not None else 0)
    data = {k: getattr(view, k) for k in PUBLIC}
    data.update(player=seat, board=board_data(view.board), phase=view.phase.name, actions=[])
    data.update(offers_left=MAX_OFFERS - len(view.offers) if view.player_trades else 0,
                offer=action_data(view.pending_offer, view) if view.pending_offer else None,
                accepted=view.accepted)
    if seat is not None:
        data.update({k: getattr(view, k) for k in PRIVATE})
        if seat == view.current_player and not game.is_over:
            data["actions"] = [action_data(i, view) for i in game.legal_actions()]
    if game.is_over:
        # Reveal final scores only. Never transmit any other player's actual cards.
        data["scores"] = [game.state.public_view(p).my_vp for p in range(view.num_players)]
    return data


def describe(i: int, before: PublicView, after: PublicView) -> str:
    kind, a, b = decode(i)
    if kind.name == "OFFER":
        return f"offered {_cards(a)} for {_cards(b)}"
    if kind.name == "CONFIRM":
        assert before.pending_offer is not None
        _, give, want = decode(before.pending_offer)
        return f"traded {_cards(give)} for {_cards(want)} with seat {a+1}"
    if kind.name == "TRADE":
        return "traded" + action_data(i, before)["label"][5:]
    if kind.name == "MOVE_ROBBER":
        return "moved the robber" + (f" and stole from seat {b+1}" if b >= 0 else "")
    if kind.name == "BUILD_ROAD" and (tiles := found(before, after)):
        land = [after.board.resources[t] for t in tiles]
        return "built a road and found " + " and ".join(RESOURCES[r] if r >= 0 else "desert" for r in land)
    return {
        "ACCEPT": "accepted the offer", "DECLINE": "declined the offer",
        "CANCEL": "withdrew the offer",
        "ROLL": f"rolled {after.dice_roll}", "END_TURN": "ended the turn",
        "BUY_DEV": "bought a development card", "PLAY_KNIGHT": "played a Knight",
        "PLAY_ROAD_BUILDING": "played Road Building", "BUILD_SETTLEMENT": "built a settlement",
        "BUILD_CITY": "built a city", "BUILD_ROAD": "built a road",
        "PLAY_MONOPOLY": "played Monopoly", "PLAY_YEAR_OF_PLENTY": "played Year of Plenty",
        "DISCARD": "discarded a card",
    }[kind.name]
