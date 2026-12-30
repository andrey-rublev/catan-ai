"""The screen coach against whole drawn screens of games that bots played."""
from random import Random

from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.engine.board import TILE_VERTICES
from catan.server.app import create_app
from catan.table import panels
from catan.table.screen_coach import Unclear, see

from .test_screen import draw

COLORS = ["orange", "blue", "red", "green"]
CREAM, GREY = (235, 230, 218), (165, 162, 154)
W = 36


def play(seed, turns):
    game = Game.new(4, seed=seed)
    bot = HeuristicBot(trades=False)
    while game.state.phase != Phase.OVER and not (
            game.state.turn >= turns and game.state.phase == Phase.MAIN):
        game.step(bot.choose(game.state.public_view(game.current_player), game.legal_actions()))
    return game.state


def figures(image, x, y, height, value, ink):
    """Write a number with its right end at x."""
    for c in reversed(str(value)):
        cells, width = panels.SHAPES[int(c)], round(panels.WIDTHS[int(c)] * height)
        x -= width
        rows, columns = np.arange(height) * 12 // height, np.arange(width) * 8 // width
        part = image[y:y + height, x:x + width]
        part[:] = part + (np.array(ink) - part) * cells[rows][:, columns][..., None]
        x -= 2


def card(image, right, top, w, color, count):
    image[top:top + round(1.48 * w), right - w:right] = color
    half = w // 2 + 3
    image[top:top + half, right - half:right] = panels.BADGE
    figures(image, right - 3, top + 5, round(.32 * w), count, (255, 255, 255))


def screen(state, me=3, blank=(), dice=None):
    """A picture of the game. The seats are listed so that ``me`` is the last."""
    seats = [(me + 1 + i) % 4 for i in range(4)]
    paint = {seat: COLORS[i] for i, seat in enumerate(seats)}
    towns = {v: paint[o] for v, o in enumerate(state.owners) if o >= 0}
    cities = {v for v, b in enumerate(state.buildings) if b == 2}
    roads = {e: paint[o] for e, o in enumerate(state.roads) if o >= 0}
    total = max(2, state.dice_roll)
    dice = dice or (max(1, total - 6), total - max(1, total - 6))
    left = draw(state.board, 60, (590, 420), towns, roads, state.robber, (1000, 1180), cities, dice)
    image = np.concatenate([left, np.full((1000, 440, 3), CREAM, np.uint8)], 1)
    for i, count in enumerate([*state.bank, len(state.dev_deck)]):
        color = [*panels.CARDS, panels.PURPLE][i]
        card(image, 1260 + round(i * 1.42 * W), 200, W, color, count)
    for row, seat in enumerate(seats):
        top = 300 + 150 * row
        image[top - 20:top + 80, 1190:] = CREAM if state.turn_player == seat else GREY
        yy, xx = np.mgrid[top - 15:top + 55, 1200:1270]
        image[top - 15:top + 55, 1200:1270][np.hypot(yy - top - 20, xx - 1235) < 24] = panels.AVATAR[COLORS[row]]
        if row not in blank:
            card(image, 1360 - round(1.31 * W), top, W, (120, 150, 200), sum(state.resources[seat]))
        card(image, 1360, top, W, panels.PURPLE, sum(state.dev_cards[seat]))
        figures(image, 1360 + round(1.1 * W), top + 43, 12, state.knights[seat], (55, 50, 50))
    image[735:840, 5:400] = CREAM  # The strip under the viewer's cards.
    x = 60
    for r, n in enumerate(state.resources[me]):
        if n:
            card(image, x, 748, 44, panels.CARDS[r], n)
            x += 60
    return image, seats


@pytest.mark.parametrize("seed, turns", [(1, 9), (2, 18), (3, 30), (4, 44), (5, 60)])
def test_a_whole_screen_becomes_the_position(seed, turns):
    state = play(seed, turns)
    me = (state.turn_player + seed) % 4
    image, seats = screen(state, me)
    sight = see(image)
    got = sight.tracker.state
    back = {seat: i for i, seat in enumerate(seats)}
    assert got.owners == [back.get(o, -1) for o in state.owners] and got.buildings == state.buildings
    assert got.roads == [back.get(o, -1) for o in state.roads] and got.robber == state.robber
    assert got.board.vertex_harbor == state.board.vertex_harbor
    assert sight.hand == state.resources[me]
    assert list(sight.tracker.belief.totals()) == [sum(state.resources[s]) for s in seats]
    assert got.knights == [state.knights[s] for s in seats] and got.turn_player == back[state.turn_player]
    assert not any("bank" in note for note in sight.notes)
    assert sight.dev_cards == sum(state.dev_cards[me])
    assert (sight.ahead() is None) == (state.turn_player == me)


@pytest.mark.parametrize("seed, steps", [(300, 0), (301, 5), (302, 9), (300, 14), (304, 13), (305, 15)])
def test_the_opening(seed, steps):
    game, bot = Game.new(4, seed=seed), HeuristicBot(trades=False)
    for _ in range(steps):
        game.step(bot.act(game, game.legal_actions()))
    state = game.state
    state.turn_player = game.current_player
    image, seats = screen(state, game.current_player)
    tracker = see(image).tracker
    seat = {COLORS[i]: q for i, q in enumerate(seats)}
    real = [seat[c] for c in tracker.start.colors] + [-1]
    assert [real[o] for o in tracker.state.owners] == state.owners and [real[o] for o in tracker.state.roads] == state.roads
    assert tracker.state.phase == state.phase and real[tracker.state.current_player] == game.current_player
    assert list(tracker.view().resources) == state.resources[game.current_player]
    assert list(tracker.belief.totals()) == [sum(state.resources[q]) for q in real[:4]]


def test_a_city_behind_the_robber_is_remembered():
    state = play(106, 48)
    image, _ = screen(state, 2)
    hidden = 12
    assert state.buildings[hidden] == 2
    first = see(image)
    assert first.tracker.state.buildings[hidden] == 1 and any("robber covers" in note for note in first.notes)
    clear = state.clone()
    clear.robber = next(t for t in range(19) if hidden not in TILE_VERTICES[t] and t != state.robber)
    before = see(screen(clear, 2)[0])
    after = see(image, before=before)
    assert after.tracker.state.buildings[hidden] == 2 and not any("robber covers" in note for note in after.notes)
    assert see(image, before=after).tracker.state.buildings[hidden] == 2


def test_what_cannot_be_read_is_said():
    state = play(2, 18)
    with pytest.raises(Unclear, match="board"):
        see(np.zeros((500, 900, 3), np.uint8))
    with pytest.raises(Unclear, match="panels"):
        see(screen(state)[0][:, :1180])
    with pytest.raises(Unclear, match="cards"):
        see(screen(state, blank=(1,))[0])


def test_one_missing_count_follows_from_the_total():
    from catan.table.screen_coach import _complete
    cards = [3, None, 0]
    _complete(cards, 5)
    assert cards == [3, 2, 0]
    _complete(two := [None, None], 5)
    assert two == [None, None]


def test_the_robber_and_a_discard_can_be_asked_for():
    state = play(3, 30)
    image, _ = screen(state, state.turn_player)
    assert see(image, "robber").tracker.state.phase == Phase.ROBBER
    big = sum(state.resources[state.turn_player]) > 7
    assert bool(see(image, "discard").tracker.now.pending[3]) == big


def test_the_web_side(tmp_path):
    state = play(2, 18)
    image, _ = screen(state, state.turn_player)
    data = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)]).tobytes()
    size = dict(width=image.shape[1], height=image.shape[0])
    with TestClient(create_app(tmp_path, games=tmp_path / "games")) as web:
        assert web.post("/api/screen", params=size, content=data).status_code == 403  # Nobody confirmed.
        size["agreed"] = True
        assert web.post("/api/screen", params=size, content=data[:-4]).status_code == 400
        assert web.post("/api/screen", params=size, content=data + b"0000").status_code == 413
        assert web.post("/api/screen", params=size, content=data, headers={"Origin": "https://elsewhere.test"}).status_code == 403
        got = web.post("/api/screen", params=size, content=data).json()
        assert got["me"] == got["turn"] == 3 and got["hand"] == state.resources[state.turn_player]
        dark = web.post("/api/screen", params=size, content=bytes(len(data))).json()
        assert "board" in dark["unclear"]
        assert web.get("/api/screen/nothing/advice").status_code == 410
        advice = web.get(f"/api/screen/{got['key']}/advice").json()
        assert 1 <= len(advice["moves"]) <= 3 and not advice["ahead"]
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and p.stat().st_size > 100_000]  # No picture is kept.


@pytest.mark.parametrize("w", [30, 36, 41, 47])
def test_no_figure_of_a_count_is_lost(w):
    image = np.full((120, 120, 3), CREAM, np.uint8)
    for n in range(26):
        card(image, 90, 20, w, (120, 150, 200), n)
        assert panels._badge(image, 90, 20, w) in (n, None)
