"""The coach above the game, on drawn screens. The windows themselves need Windows."""
import os

import numpy as np
import pytest

if os.name != "nt":
    pytest.skip("The coach over the game needs Windows", allow_module_level=True)

from fastapi.testclient import TestClient

from catan.engine.board import EDGE_VERTICES, TILE_XY, VERTEX_XY
from catan.overlay import coach, guide
from catan.overlay.coach import Mind, Overlay
from catan.server.app import create_app
from catan.table.screen_coach import see
from tests.screen.test_coach import play, screen as drawn



def screen(state, me):
    return drawn(state, me=me)[0]


SAFE = {"Sec-Fetch-Site": "same-origin"}


@pytest.fixture(scope="module")
def image():
    return screen(play(5, 40), me=play(5, 40).current_player)


@pytest.fixture(scope="module")
def layout(image):
    return see(image).layout


def move(kind, a=-1, b=-1, **more):
    return dict(id=1, kind=kind, a=a, b=b, label="Do it", reason="Because", chance=.4, **more)


def advice(*moves, ahead=False):
    return lambda sight: dict(source="Hard", chances=[.1, .2, .3, .4], moves=list(moves), note=None, ahead=ahead)


def settle(mind, image, at=0.):
    for k in range(3):
        mind.look(image, at + k)
    return mind


def middle(mark):
    a, b, c, d = mark.box
    return (a + c) / 2, (b + d) / 2


def test_places_on_the_board_are_where_they_were_drawn(layout) -> None:
    # ``screen`` draws the island with sides of 60 around (590, 420).
    x, y = layout.at(TILE_XY[9])
    assert abs(x - 590) < 3 and abs(y - 420) < 3
    e = 20
    want = np.mean([layout.at(VERTEX_XY[v]) for v in EDGE_VERTICES[e]], 0)
    assert np.allclose(middle(guide.opening(move("BUILD_ROAD", e), layout)[0]), want, atol=2)
    town = guide.opening(move("BUILD_SETTLEMENT", 7), layout)[0]
    assert abs(middle(town)[0] - layout.at(VERTEX_XY[7])[0]) < 1
    assert len(guide.opening(move("MOVE_ROBBER", 3), layout)) == 0


def buttons(image, layout, shift=0):
    """Six light buttons on blue, as wide and as far apart as in the game."""
    out, truth = image.copy(), []
    x0, y, w = layout.own
    out[int(y - 1.6 * w):int(y + 1.6 * w), int(layout.left - 16 * w):int(layout.left)] = guide.SEA
    for k in range(6):
        cx = x0 - (5.9 + 2.37 * k) * w + shift
        box = [round(v) for v in (cx - 1.12 * w, y - 1.12 * w, cx + 1.12 * w, y + 1.12 * w)]
        out[box[1]:box[3], box[0]:box[2]] = 120, 205, 215
        truth.append(box)
    return out, truth


def test_the_buttons_are_found_where_they_are_drawn(image, layout) -> None:
    picture, truth = buttons(image, layout, shift=-6)
    assert np.allclose(guide.buttons(picture, layout), truth, atol=2)
    picture[:] = 0  # Nothing to see: the usual places.
    assert np.allclose(guide.buttons(picture, layout), buttons(image, layout)[1], atol=4)


def test_a_road_marks_its_button_first_and_then_its_place(image, layout) -> None:
    picture, truth = buttons(image, layout)
    first, second = guide.marks(move("BUILD_ROAD", 20), picture, layout)
    assert np.allclose(first.box, truth[guide.ROAD], atol=2) and second.points
    assert np.allclose(guide.marks(move("END_TURN"), picture, layout)[0].box, truth[guide.END], atol=2)


def signs(image, x, y, size=26, gap=20, ground=(250, 250, 250)):
    out = image.copy()
    out[y - 12:y + size + 12, x - 12:x + 2 * size + gap + 12] = ground
    out[y:y + size, x:x + size] = 40, 190, 60
    out[y:y + size, x + size + gap:x + 2 * size + gap] = 225, 50, 45
    return out


def test_accept_and_decline_are_marked_only_when_they_are_certain(image, layout) -> None:
    assert guide.answers(image, layout) is None
    offered = signs(image, 60, 40)
    accept, decline = guide.answers(offered, layout)
    assert accept[0] < 60 < 86 < accept[2] and decline[0] < 106 < 132 < decline[2]
    assert guide.marks(move("DECLINE"), offered, layout)[0].box == decline
    assert guide.marks(move("ACCEPT"), offered, layout)[0].box == accept
    assert guide.answers(signs(offered, 60, 120), layout) is None  # Two offers: which one?
    assert guide.marks(move("DECLINE"), image, layout) == []


def test_the_panel_takes_free_sea_and_stays_there(image, layout) -> None:
    taken = guide.busy(image, layout)
    x, y, free = guide.place(taken, 200, 200, layout.at((-6, 6)))
    assert free and x + 200 <= layout.left
    assert not taken[y // 8:(y + 200) // 8, x // 8:(x + 200) // 8].any()
    assert guide.place(taken, 200, 200, (0, 0), (x, y)) == (x, y, True)
    taken[y // 8:(y + 200) // 8, x // 8:(x + 200) // 8] = True
    assert guide.place(taken, 200, 200, (0, 0), (x, y))[:2] != (x, y)


def test_each_part_of_the_panel_can_be_clicked() -> None:
    panel = guide.Panel("Your turn", "red", "YOUR BEST MOVES", [("Build a road", "Why", "40%"), ("End turn", "", "")], 0,
                        [("Yes", "main"), ("No", "roll")], "Have you rolled yet?", ["A line"])
    for scale in (1., 1.7):
        pixels, spots = guide.draw_panel(panel, scale)
        assert [says for _, says in spots] == ["stop", "main", "roll", "move 0", "move 1"]
        assert all(0 <= a < c <= pixels.shape[1] + 1 and 0 <= b < d <= pixels.shape[0] for (a, b, c, d), _ in spots)
        assert pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, 3] > 200 and pixels[0, 0, 3] == 0
        assert (pixels[..., :3].max(2) <= pixels[..., 3]).all()  # Windows wants colors multiplied by alpha.


def test_the_best_move_is_marked_and_a_click_chooses_another(image) -> None:
    mind = settle(Mind(advice(move("END_TURN"), move("BUILD_ROAD", 20))), image)
    assert len(mind.marks(2)) == 1 and mind.panel(2).chosen == 0
    mind.press("move 1")
    assert len(mind.marks(2)) == 2 and mind.panel(2).chosen == 1
    assert mind.marks(9) == []  # Not seen for a while: no frames over something else.
    assert mind.panel(9).title == "I cannot see your game"


def test_nothing_from_an_earlier_position_stays(image) -> None:
    mind = settle(Mind(advice(move("END_TURN"))), image)
    mind.think = advice(move("BUY_DEV"))
    other = screen(play(5, 60), me=play(5, 60).current_player)
    mind.look(other, 3)
    assert mind.advice is None and mind.marks(3) == []
    settle(mind, other, 4)
    assert mind.advice["moves"][0]["kind"] == "BUY_DEV"


def test_one_failure_does_not_end_the_coach(image, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def broken(*_):
        raise ZeroDivisionError

    with ThreadPoolExecutor(1) as pool:
        mind = settle(Mind(broken, pool), image)
    assert mind.hear() and mind.panel(2).lines and mind.marks(2) == []
    monkeypatch.setattr(coach, "see", broken)
    assert mind.look(image, 3) is False and mind.panel(3).title


def test_a_plan_for_later_marks_only_what_is_asked_for(image) -> None:
    mind = settle(Mind(advice(move("BUILD_ROAD", 20), ahead=True)), image)
    assert mind.marks(2) == [] and mind.panel(2).heading.startswith("PLAN")
    mind.press("move 0")
    assert len(mind.marks(2)) == 1 and mind.marks(2)[0].points  # The place, since the button does nothing yet.


def test_a_click_says_that_nobody_took_the_offer(image) -> None:
    give, take = [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]
    mind = settle(Mind(advice(move("OFFER", event=dict(give=give, take=take)))), image)
    assert ("Nobody took it", "refused") in mind.panel(2).ask
    mind.press("refused")
    assert mind.watch.offers == [(tuple(give), tuple(take))]
    mind.look(image, 3)
    assert mind.advice is not None and mind.sight.tracker.state.offers


def test_what_it_shows_goes_through_one_loop(image) -> None:
    over, mind = Overlay(), Mind(advice(move("BUILD_ROAD", 20)))
    over.area, over.scale = (0, 0, image.shape[1], image.shape[0]), 1.
    frame = np.dstack([image[..., ::-1], np.full(image.shape[:2], 255, np.uint8)])
    looks, shown = iter(range(12)), []

    def look():
        if over._shown is not None and (not shown or shown[-1] is not over._shown):
            shown.append(over._shown)
        if next(looks, None) is None:
            over.ending.set()
        return frame

    over._follow(look, mind)
    pixels, spots, (x, y), marks = over._shown
    assert marks and marks[0].shape[2] == 4 and any(says == "move 0" for _, says in spots)
    assert len(shown) < 5  # A screen that stands still is not drawn again and again.
    taken = guide.busy(image, mind.latest.layout)
    assert taken[y // 8:(y + pixels.shape[0]) // 8, x // 8:(x + pixels.shape[1]) // 8].mean() < .05


def on_a_desktop() -> bool:
    """Services and jobs that run without anybody signed in have no screen to put windows on."""
    import ctypes
    session = ctypes.c_ulong()
    ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session))
    return session.value > 0


@pytest.mark.skipif(not on_a_desktop(), reason="No desktop here")
def test_the_windows_open_and_close() -> None:
    from catan.overlay import windows as system
    system.sharp()
    pressed = []
    layer = system.Layer("test", lambda x, y: pressed.append((x, y)))
    pixels, _ = guide.draw_panel(guide.Panel(), 1.)
    layer.show(pixels, 10, 10)
    system.user.PostMessageW(layer.window, 0x202, 0, 5 << 16 | 7)
    system.pump()
    assert pressed == [(7, 5)] and layer.shown
    layer.hide()
    layer.close()
    assert not system.Layer._made.get(layer.window)


def test_it_starts_only_with_consent_and_from_this_computer(tmp_path, monkeypatch) -> None:
    class Fake:
        running, error = False, None

        def start(self):
            self.running = True

        def stop(self):
            self.running = False

    monkeypatch.setattr(coach, "Overlay", Fake)
    monkeypatch.setattr(coach, "_current", None)
    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5)) as here:
        assert here.post("/api/screen/over", headers=SAFE).status_code == 403
        assert here.get("/api/screen/over", headers=SAFE).json()["running"] is False
        assert here.post("/api/screen/over?agreed=true", headers=SAFE).json()["running"] is True
        assert here.delete("/api/screen/over", headers=SAFE).json()["running"] is False
    with TestClient(app, base_url="http://127.0.0.1", client=("192.0.2.7", 5)) as far:
        assert far.post("/api/screen/over?agreed=true", headers=SAFE).status_code == 403
