"""Play a whole game in front of the camera and count what table mode gets right by itself.

    python -m tests.table.film --games 3 --turns 12

Bots play, a scene is drawn after every move, and the watcher sees each scene a few times, once with an arm over it. A
person enters only what no camera can see, answers questions truthfully and corrects mistakes. The numbers describe drawn
tables, not real ones.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from random import Random

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game
from catan.engine.board import COAST
from catan.table.events import Event
from catan.table.session import Session, merge
from catan.table.talk import events as understand
from catan.table.tracker import Island, Start
from catan.table.vision.geometry import FLAT
from catan.table.vision.read import COLORS, NUMBERS, Die, Reading
from catan.table.vision.render import Camera, Scene, Style, render
from catan.table.vision.watch import Watcher

from .replay import Reporter

NAMES = ["Alex", "Sam", "Priya", "Jo"]
PAINT = ["red", "blue", "white", "orange"]
SEEN = {"roll", "road", "settlement", "city", "robber"}  # What a camera over the table can report.
LOOKS = 7  # Per move. A person takes longer than the seven or so seconds that this stands for.
WORDS = "two three four five six seven eight nine ten eleven twelve".split()
See = Callable[[Scene, int, int], tuple[Reading | None, bool, tuple[int, int]]]  # Scene, throw, look within the move.


def scene(game: Game, dice: tuple[int, ...]) -> Scene:
    s, harbors = game.state, [-1] * 30
    for e, port in zip(s.board.harbor_edges, s.board.harbors):
        harbors[COAST.index(e)] = port
    paint = [COLORS.index(c) for c in PAINT]
    return Scene(list(s.board.resources), list(s.board.numbers), harbors, [paint[o] if o >= 0 else -1 for o in s.owners],
                 list(s.buildings), [paint[o] if o >= 0 else -1 for o in s.roads], s.robber, dice)


def ideal(sc: Scene, rng: np.random.Generator, blur: float = .1, places: list[tuple[float, float]] | None = None) -> Reading:
    """What a good network would say about a scene, with some doubt mixed in."""
    def one(values, size: int) -> np.ndarray:
        p = np.eye(size)[np.asarray(values)] + rng.uniform(0, 2 * blur / size, (len(values), size))
        return p / p.sum(1, keepdims=True)

    owners, roads = np.array(sc.owners), np.array(sc.roads)
    return Reading(
        1., FLAT.copy(), one([5 if r < 0 else r for r in sc.resources], 6), one([NUMBERS.index(n) for n in sc.numbers], 11),
        one((np.arange(19) == sc.robber).astype(int), 2)[:, 1], one(sc.buildings, 3), one(owners.clip(0), 8),
        one((roads >= 0).astype(int), 2)[:, 1], one(roads.clip(0), 8), one(np.array(sc.harbors) + 1, 7),
        np.ones(19), np.ones(54), np.ones(72),
        [Die(np.array(at), np.array(at), v, .97) for v, at in zip(sc.dice, places or [(6., 0.), (6., 1.)])])


def ideal_eyes(seed: int) -> See:
    rng = np.random.default_rng(seed)

    def see(sc: Scene, throw: int, look: int):
        at = np.random.default_rng([seed, throw]).uniform(5, 7, 2)
        reading = ideal(sc, rng, places=[tuple(at), (at[0], -at[1])])
        if look == 1:  # An arm hides one side of the island and shows false pieces there.
            from catan.table.vision.geometry import EDGES, VERTICES
            hidden_v, hidden_e = VERTICES[:, 0] > 1, EDGES[:, 0] > 1
            reading.see_vertices[hidden_v] = reading.see_edges[hidden_e] = .1
            reading.building[hidden_v], reading.road[hidden_e] = [.1, .8, .1], .9
        return reading, look != 1, (704, 704)

    return see


def drawn_eyes(seed: int, heldout: bool = False) -> See:
    from catan.table.vision.read import look as read

    rng = np.random.default_rng(seed)
    size = (1200, 900)
    style, camera = Style(rng, heldout), Camera(rng, size, steep=float(rng.uniform(48, 85)))

    def see(sc: Scene, throw: int, look: int):
        photo = render(sc, rng, style=style, camera=camera, size=size, hands=int(look == 1), film=seed, throw=throw)
        return read(photo.image), look != 1, (size[1], size[0])

    return see


def play(seed: int, eyes: See, turns: int = 10_000, speech: float | None = None, me: int = 0) -> Counter:
    """Follow one game. ``speech`` is how often a spoken number is understood correctly, or None for no microphone."""
    game = Game.new(4, seed=seed, player_trades=True)
    session = Session(Start(island=Island.of(game.state.board), players=NAMES, colors=PAINT, me=me))
    watcher, reporter, bots, rng = Watcher(PAINT), Reporter(game, me), HeuristicBot(), Random(seed)
    count: Counter = Counter()
    dice: tuple[int, ...] = ()
    clock, throw = 1000., 0

    def report(event: Event) -> None:
        session.report(event.model_copy(update=dict(time=clock)))

    for k in range(LOOKS):  # The camera is on before the first piece is placed.
        watcher.judge(*_judged(eyes(scene(game, dice), throw, k), session))
    while not game.is_over and game.state.turn < turns:
        truth = reporter.step(bots.act(game, game.legal_actions()))
        if truth is None:
            continue
        log = session.tracker.log
        before = len(log)
        clock += 6
        if truth.kind == "roll":
            low = rng.randint(max(1, truth.total - 6), min(6, truth.total - 1))
            dice, throw = (low, truth.total - low), throw + 1
            if speech is not None:
                said = truth.total if rng.random() < speech else rng.randint(2, 12)
                for e in understand(WORDS[said - 2], session.tracker, confidence=.7):
                    report(e.model_copy(update=dict(source="voice")))
        for k in range(LOOKS):
            clock += .7
            look = watcher.judge(*_judged(eyes(scene(game, dice), throw, k), session))
            count["looks"] += 1
            count["looks with the island"] += look.found
            for event in look.events:
                report(event)
        kind = truth.kind
        new = [e for e in log[before:] if not e.implied]
        right = [e for e in new if merge(e, truth) is not None]
        for e in new:
            if merge(e, truth) is None:
                count["wrong entries"] += 1
                count["wrong", e.kind] += 1
        if len(right) < len(new):
            while len(session.tracker.log) > before:
                session.undo()
            right = []
        if kind in SEEN:
            count[kind, "all"] += 1
        asked = 0
        while not right and asked < 4:
            question = next((q for q in session.questions if merge(q.event, truth) is not None), None)
            if question is None:
                break
            asked += 1
            if session.answer(question.id, True, getattr(truth, question.field) if question.field else None):
                right = [truth]
        if kind in SEEN:
            count[kind, "asked" if asked else "alone" if right else "missed"] += 1
        if not right:
            session.enter(truth.model_copy(update=dict(time=clock)), force=True)
        for q in list(session.questions):
            count["false questions"] += 1
            count["false question", q.event.kind] += 1
            session.answer(q.id, False)
        for seat in session.tracker.uncounted():
            hand = game.state.resources[seat]
            session.enter(Event(kind="recount", seat=seat, **(dict(cards=hand) if seat == me else dict(total=sum(hand)))), True)
        s, t = game.state, session.tracker.state
        assert (t.owners, t.roads, t.buildings, t.robber) == (s.owners, s.roads, s.buildings, s.robber)
    count["games"] += 1
    return count


def _judged(seen, session: Session):
    reading, still, size = seen
    return reading, session.tracker, still, size


def table(total: Counter) -> str:
    lines = [f"{'':12}{'happened':>9}{'recorded alone':>16}{'after a tap':>13}{'missed':>8}"]
    for kind in ("roll", "settlement", "city", "road", "robber"):
        n = max(1, total[kind, "all"])
        lines.append(f"{kind:12}{total[kind, 'all']:9}" + "".join(
            f"{total[kind, x] / n:{w}.1%}" for x, w in (("alone", 16), ("asked", 13), ("missed", 8))))
    wrong = {k[1]: v for k, v in total.items() if isinstance(k, tuple) and k[0] == "wrong"}
    false = {k[1]: v for k, v in total.items() if isinstance(k, tuple) and k[0] == "false question"}
    return "\n".join([*lines, f"wrong entries {total['wrong entries']} {wrong}, needless questions {total['false questions']} {false}",
                      f"{total['games']} games, {total['looks']} looks, island found in "
                      f"{total['looks with the island'] / max(1, total['looks']):.1%}"])


def _one(job: tuple[int, bool, int, float | None]) -> Counter:
    import cv2
    cv2.setNumThreads(1)
    seed, heldout, turns, speech = job
    return play(seed, drawn_eyes(seed, heldout), turns, speech)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--first", type=int, default=500)
    parser.add_argument("--heldout", action="store_true", help="fonts, colours and tables that training never used")
    parser.add_argument("--speech", type=float, help="share of spoken numbers understood, such as 0.7")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    total: Counter = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for c in pool.map(_one, [(args.first + i, args.heldout, args.turns, args.speech) for i in range(args.games)]):
            total.update(c)
    print(table(total))


if __name__ == "__main__":
    main()
