"""The public wire format is deliberately allowlisted, including spectator data."""
from typing import Any

from catan.engine import Board, Game, PublicView, decode

RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
LABELS = {
    "ROLL": "Roll dice", "END_TURN": "End turn", "BUY_DEV": "Buy development card",
    "PLAY_KNIGHT": "Play Knight", "PLAY_ROAD_BUILDING": "Play Road Building",
    "BUILD_SETTLEMENT": "Build settlement", "BUILD_CITY": "Build city",
    "BUILD_ROAD": "Build road", "PLAY_MONOPOLY": "Monopoly",
    "PLAY_YEAR_OF_PLENTY": "Year of Plenty", "TRADE": "Trade", "DISCARD": "Discard",
    "MOVE_ROBBER": "Move robber",
}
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
        "resources", "numbers", "vertex_tiles",
    )}


def action_data(i: int, view: PublicView) -> dict[str, Any]:
    kind, a, b = decode(i)
    name = kind.name
    label = LABELS[name]
    if name == "TRADE":
        label += f" {view.trade_rates[view.player][a]} {RESOURCES[a]} for 1 {RESOURCES[b]}"
    elif name == "MOVE_ROBBER":
        label += f" to tile {a+1}" + (f" and steal from seat {b+1}" if b >= 0 else "")
    elif name.startswith("BUILD_"):
        label += f" at {'edge' if name == 'BUILD_ROAD' else 'site'} {a+1}"
    elif a >= 0:
        label += f" {RESOURCES[a]}" + (f" + {RESOURCES[b]}" if b >= 0 else "")
    return dict(id=i, kind=name, a=a, b=b, label=label)


def snapshot(game: Game, seat: int | None) -> dict[str, Any]:
    view = game.state.public_view(seat if seat is not None else 0)
    data = {k: getattr(view, k) for k in PUBLIC}
    data.update(player=seat, board=board_data(view.board), phase=view.phase.name, actions=[])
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
    if kind.name == "TRADE":
        return "traded" + action_data(i, before)["label"][5:]
    if kind.name == "MOVE_ROBBER":
        return "moved the robber" + (f" and stole from seat {b+1}" if b >= 0 else "")
    return {
        "ROLL": f"rolled {after.dice_roll}", "END_TURN": "ended the turn",
        "BUY_DEV": "bought a development card", "PLAY_KNIGHT": "played a Knight",
        "PLAY_ROAD_BUILDING": "played Road Building", "BUILD_SETTLEMENT": "built a settlement",
        "BUILD_CITY": "built a city", "BUILD_ROAD": "built a road",
        "PLAY_MONOPOLY": "played Monopoly", "PLAY_YEAR_OF_PLENTY": "played Year of Plenty",
        "DISCARD": "discarded a card",
    }[kind.name]
