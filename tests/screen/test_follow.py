"""The coach follows turns: the roll, a 7, knights and trade offers."""
from random import Random

import numpy as np

from catan.engine import Phase
from catan.engine.board import TILE_VERTICES
from catan.table import advice
from catan.table.follow import Base, Watch
from catan.table.screen_coach import see
from catan.table.screen_log import offer as read_offer

from .test_coach import CREAM, play, screen

INK, BLUE = (15, 15, 15), (50, 105, 190)
WOOD, SHEEP, WHEAT = (45, 200, 30), (125, 212, 5), (225, 148, 45)


def table(seed=2, turns=18):
    """A game in the middle of a turn, seen by the player before the one who plays."""
    state = play(seed, turns)
    return state.clone(), (state.turn_player + 1) % 4


def look(state, me, watch, times=2, **more):
    for _ in range(times):
        sight = see(screen(state, me)[0], watch=watch, **more)
    return sight


def labels(sight):
    return [m["label"] for m in advice.advise(sight.tracker)["moves"]]


def test_nothing_but_the_dice_before_the_roll():
    state, me = table()
    state.dice_roll, watch = 5, Watch()
    assert look(state, me, watch).rolled is None
    state.turn_player = me
    before = look(state, me, watch)
    assert before.rolled is False and before.tracker.state.phase == Phase.PRE_ROLL
    assert labels(before) == ["Roll the dice"]
    state.dice_roll = 9
    after = look(state, me, watch)
    assert after.rolled and after.tracker.state.phase == Phase.MAIN and "Roll the dice" not in labels(after)


def test_the_same_number_again_is_noticed_from_the_cards():
    state, me = table()
    watch = Watch()
    look(state, me, watch)
    state.turn_player = me
    assert look(state, me, watch).rolled is False
    state.resources[me][0] += 1
    state.bank[0] -= 1
    assert look(state, me, watch).rolled


def test_the_viewer_can_say_that_they_rolled():
    state, me = table()
    watch = Watch()
    look(state, me, watch)
    state.turn_player = me
    assert look(state, me, watch).rolled is False
    assert look(state, me, watch, 1, now="main").rolled
    assert look(state, me, watch).rolled
    assert look(state, me, watch, 1, now="roll").rolled is False


def test_a_seven_asks_for_the_robber_once():
    state, me = table()
    state.dice_roll, watch = 5, Watch()
    look(state, me, watch)
    state.turn_player = me
    look(state, me, watch)
    state.dice_roll = 7
    state.resources[me] = [1, 1, 0, 0, 0]
    sight = look(state, me, watch)
    assert sight.tracker.state.phase == Phase.ROBBER
    assert all(label.startswith("Move the robber") for label in labels(sight))
    towns = {v for v, o in enumerate(state.owners) if o >= 0}
    state.robber = next(t for t in range(19) if t != state.robber and not towns & set(TILE_VERTICES[t]))
    assert look(state, me, watch).tracker.state.phase == Phase.MAIN


def test_no_robber_without_a_seven_or_a_knight():
    state, me = table()
    state.dice_roll, watch = 7, Watch()  # The 7 belongs to the player before.
    look(state, me, watch)
    state.turn_player = me
    assert look(state, me, watch).tracker.state.phase == Phase.PRE_ROLL
    state.dice_roll = 8
    assert look(state, me, watch).tracker.state.phase == Phase.MAIN
    state.knights[me] += 1
    assert look(state, me, watch).tracker.state.phase == Phase.ROBBER


def test_a_seven_asks_for_a_discard_until_it_is_done():
    state, me = table()
    state.dice_roll, watch = 5, Watch()
    look(state, me, watch)
    state.turn_player = (me + 1) % 4
    state.resources[me] = [3, 3, 2, 1, 0]
    look(state, me, watch)
    state.dice_roll = 7
    sight = look(state, me, watch)
    assert sight.tracker.now.pending[3] == 4 and advice.advise(sight.tracker)["moves"]
    state.resources[me] = [2, 2, 1, 0, 0]
    assert not look(state, me, watch).tracker.now.pending[3]


def log(image, words, icons, more=()):
    """Write 'Blue ... (cards) ... (cards)' as the last line of a log above the bank."""
    left, top, width = 1010, 20, 355
    image[top:top + 150, left:left + width] = CREAM
    y = top + 90
    image[y:y + 20, left + 30:left + 40] = (30, 55, 75)

    def text(x, long, color):
        for k in range(0, long - 3, 8):
            image[y + 3:y + 17, x + k:x + k + 4] = color
        return x + long + 6

    x = text(left + 52, 38, BLUE)
    for long, cards in zip(words, icons):
        x = text(x, long, INK)
        for color in cards:
            image[y - 2:y + 21, x:x + 17] = (60, 60, 40)
            image[y - 1:y + 20, x + 1:x + 16] = color
            x += 22
    return image


def test_an_offer_in_the_log_is_read():
    ground = np.full((400, 1400, 3), (9, 103, 166), np.uint8)
    colors = ["orange", "blue", "red", "green"]
    got = read_offer(log(ground.copy(), (114, 24), ((WOOD, WHEAT), (SHEEP,))), 1020, 300, colors)
    assert got == ("blue", [1, 0, 0, 1, 0], [0, 0, 1, 0, 0])
    assert read_offer(log(ground.copy(), (40, 65), ((WOOD, WHEAT), (SHEEP,))), 1020, 300, colors) is None  # Gave and got.
    assert read_offer(log(ground.copy(), (88,), ((WOOD, WHEAT),)), 1020, 300, colors) is None  # Discarded.
    assert read_offer(ground, 1020, 300, colors) is None


def test_offers_are_judged():
    state, me = table()
    state.turn_player = (me + 1) % 4
    state.resources[me] = [2, 0, 1, 0, 0]
    image = screen(state, me)[0]
    swap = see(image, offer=([0, 0, 0, 1, 0], [1, 0, 0, 0, 0]))
    assert {label.split()[0] for label in labels(swap)} == {"Accept", "Decline"}
    mixed = advice.advise(see(image, offer=([0, 0, 0, 1, 1], [1, 0, 1, 0, 0])).tracker)
    assert {m["label"].split()[0] for m in mixed["moves"]} == {"Accept", "Decline"} and mixed["moves"][0]["chance"]
    poor = advice.advise(see(image, offer=([1, 0, 0, 0, 0], [0, 0, 0, 0, 2])).tracker)
    assert [m["label"].split()[0] for m in poor["moves"]] == ["Decline"]


def test_a_hidden_number_is_remembered():
    state, me = table()
    watch = Watch()
    clear = look(state, me, watch, 3).tracker.start.island
    board = dict(resources=clear.resources, numbers=[0 if k == 4 else n for k, n in enumerate(clear.numbers)],
                 harbors=dict(zip(clear.harbor_edges, clear.harbors)))
    assert watch.island(board)["numbers"] == clear.numbers
    other = play(9, 12)
    turns = watch.turns
    assert look(other, 0, watch).tracker.start.island.numbers == list(other.board.numbers) and watch.turns > turns


def step(watch, player, dice, follows=True, times=2):
    for _ in range(times):
        watch.dice(dice)
        watch.turn(player, False, follows)
    return watch.rolled


def test_a_missed_roll_is_not_taken_for_the_viewers():
    watch = Watch()
    step(watch, "red", (1, 2)), step(watch, "blue", (1, 2))
    assert step(watch, "green", (4, 4)) is None  # Blue's roll was missed, or Green was quick.
    assert step(watch, "green", (3, 4)) and watch.roll == (3, 4)


def test_a_missed_player_is_noticed():
    watch = Watch()
    step(watch, "red", (1, 2)), step(watch, "blue", (1, 2))
    assert step(watch, "blue", (2, 2))
    assert step(watch, "red", (5, 5), follows=False) is None


def test_a_quick_roll_after_a_whole_turn_counts():
    watch = Watch()
    step(watch, "red", (1, 2)), step(watch, "blue", (1, 2))
    assert step(watch, "blue", (2, 2)) and step(watch, "green", (4, 4))


def test_a_roll_shows_that_a_started_watch_was_before_it():
    watch = Watch()
    assert step(watch, "red", (1, 2)) is None
    assert step(watch, "red", (6, 1)) and watch.robber


def test_the_viewers_word_holds_until_the_dice_change():
    watch = Watch()
    step(watch, "red", (1, 2)), step(watch, "blue", (3, 3))
    for _ in range(3):
        step(watch, "blue", (3, 3), times=1), watch.say(False)
        assert watch.rolled is False
    step(watch, "blue", (5, 2)), watch.say(False)
    assert watch.rolled and watch.robber


def own_turn(cards, seed=2, turns=18):
    """The viewer's turn after the roll, with these cards. The others get what is needed to keep 19 of each."""
    state, me = table(seed, turns)
    watch = Watch()
    look(state, me, watch)
    state.bank = [b + old - new for b, old, new in zip(state.bank, state.resources[me], cards)]
    state.turn_player, state.resources[me] = me, list(cards)
    look(state, me, watch)
    watch.say(True)
    return state, me, watch


def test_an_offer_nobody_took_is_not_suggested_again():
    state, me, watch = own_turn([2, 1, 0, 0, 0])
    first = look(state, me, watch)
    offers = [m for m in advice.advise(first.tracker)["moves"] if m["kind"] == "OFFER"]
    assert not first.tracker.state.offers
    give, take = [1, 0, 0, 0, 0], [0, 0, 0, 1, 0]
    for swap in [(m["event"]["give"], m["event"]["take"]) for m in offers] or [(give, take)]:
        watch.refuse(*swap)
    after = look(state, me, watch)
    assert after.key != first.key and after.tracker.state.offers
    again = {m["id"] for m in advice.advise(after.tracker)["moves"]}
    assert not again & {m["id"] for m in offers} and again
    state.turn_player = (me + 1) % 4
    look(state, me, watch)
    assert not watch.offers


def test_the_viewers_own_offer_is_seen_in_the_log(monkeypatch):
    state, me, watch = own_turn([2, 1, 0, 0, 0])
    line = "green", [1, 0, 0, 0, 0], [0, 0, 0, 1, 0]  # The viewer is green.
    monkeypatch.setattr("catan.table.screen_coach.screen_log.offer", lambda *_: line)
    sight = look(state, me, watch)
    assert sight.asking and watch.offers and sight.tracker.now.offer is None
    assert advice.for_screen(sight)["note"] == "If nobody takes your offer:"
    state.resources[me] = [1, 1, 0, 1, 0]  # Somebody took it, and the log is slower than the cards.
    state.resources[(me + 1) % 4][0] += 1
    state.resources[(me + 1) % 4][3] -= 1
    look(state, me, watch)
    assert not watch.offers


def test_development_cards_are_remembered_when_one_is_played_or_bought():
    watch = Watch()
    watch._base = Base(20, 5, 2, 0)
    assert watch.held([1, 0, 0, 1, 0], 2, 0, True) == ([1, 0, 0, 1, 0], [0] * 5)
    assert watch.held([1, 0, 0, 1, 0], 3, 0, True) == ([1, 0, 0, 1, 0], [0] * 5)  # The new one is not known yet.
    assert watch.held([2, 0, 0, 1, 0], 3, 0, True) == ([2, 0, 0, 1, 0], [1, 0, 0, 0, 0])  # One knight can still be played.
    assert watch.held([2, 0, 0, 1, 0], 2, 1, True)[0] == [1, 0, 0, 1, 0]
    assert watch.held([1, 0, 0, 1, 0], 1, 1, True)[0] == [1, 0, 0, 0, 0]  # Not a knight, so the monopoly.
    assert watch.held([0, 1, 0, 1, 0], 1, 1, True)[0] == [0] * 5  # Which one? Ask.


def test_only_one_development_card_in_a_turn():
    state, me, watch = own_turn([1, 0, 0, 0, 0])
    deck = state.dev_cards[me]
    deck[:] = [2, 0, 0, 0, 0]
    look(state, me, watch)
    held = [2, 0, 0, 0, 0]
    assert look(state, me, watch, dev_cards=held).tracker.state.dev_played is False
    deck[0], state.knights[me] = 1, state.knights[me] + 1
    towns = {v for v, o in enumerate(state.owners) if o >= 0}
    state.robber = next(t for t in range(19) if t != state.robber and not towns & set(TILE_VERTICES[t]))
    sight = look(state, me, watch, dev_cards=held)
    assert sight.held == [1, 0, 0, 0, 0] and sight.tracker.state.dev_played
    assert not any(m["kind"] == "PLAY_KNIGHT" for m in advice.advise(sight.tracker)["moves"])


def test_drawing_level_does_not_take_the_largest_army():
    state, me = table()
    watch = Watch()
    state.knights = [0] * 4
    state.knights[me] = 3
    first = look(state, me, watch)
    assert first.tracker.state.largest_army == 3
    state.knights[(me + 1) % 4] = 3
    assert look(state, me, watch, before=first).tracker.state.largest_army == 3
