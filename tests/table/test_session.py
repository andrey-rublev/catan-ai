"""The inbox where camera and microphone reports meet the rules, and the advice on a tracked game."""
from random import Random

import pytest

from catan.engine import Board, Game
from catan.server.policies import Policy
from catan.table import advice
from catan.table.events import SURE, Event
from catan.table.session import Session
from catan.table.tracker import Island, Start, Tracker

from .replay import Reporter


def played(moves: int, seed: int = 3, me: int = 0) -> tuple[Session, Game]:
    """A session that followed a random game up to the start of somebody's turn."""
    game, rng = Game.new(4, seed=seed), Random(seed)
    board = game.state.board
    session = Session(Start(island=Island.of(board), players=["Alex", "Sam", "Priya", "Jo"], me=me,
                            colors=["red", "blue", "white", "orange"]))
    report = Reporter(game, me)
    while len(session.tracker.log) < moves or game.state.phase.name != "PRE_ROLL":
        event = report.step(rng.choice([m for m in game.legal_actions()]))
        if event:
            session.enter(event)
    return session, game


def roll(total: int, source: str, confidence: float, time: float) -> Event:
    return Event(kind="roll", total=total, source=source, confidence=confidence, time=time)


def test_hearing_and_seeing_the_same_roll_records_it_once():
    session, _ = played(30)
    before = len(session.tracker.log)
    assert session.report(roll(8, "voice", .7, 100)) == "asked"
    assert session.report(roll(8, "camera", .7, 102)) == "confirmed"
    assert len(session.tracker.log) == before + 1 and not session.questions
    entry = session.tracker.log[-1]
    assert entry.total == 8 and entry.also == ["voice"] or entry.also == ["camera"]
    assert entry.confidence > .9
    assert session.report(roll(8, "voice", .8, 105)) == "confirmed"
    assert len(session.tracker.log) == before + 1


def test_disagreeing_dice_ask_and_the_answer_corrects_the_log():
    session, _ = played(30)
    session.report(roll(8, "camera", .95, 100))
    before = len(session.tracker.log)
    assert session.report(roll(9, "voice", .9, 103)) == "asked"
    question = session.questions[0]
    assert "8" in question.reason and "9" in question.reason
    session.answer(question.id, True)
    assert len(session.tracker.log) == before and session.tracker.log[-1].total == 9
    assert not session.questions


def test_a_later_roll_belongs_to_the_next_player():
    session, _ = played(30)
    session.report(roll(8, "camera", .95, 100))
    first = session.tracker.log[-1].seat
    assert session.report(roll(9, "camera", .95, 112)) == "recorded"
    last = session.tracker.log[-1]
    assert last.total == 9 and last.seat == (first + 1) % 4
    assert session.tracker.log[-2].kind == "end" and session.tracker.log[-2].implied


def test_a_persons_entry_wins_over_a_sensor():
    session, _ = played(30)
    session.enter(roll(8, "manual", 1, 100))
    assert session.report(roll(5, "voice", .9, 101)) == "ignored"
    assert session.tracker.log[-1].total == 8


def test_saying_no_changes_nothing():
    session, _ = played(30)
    before = session.tracker.save()
    session.report(roll(8, "voice", .7, 100))
    session.answer(session.questions[0].id, False)
    assert session.tracker.save() == before and not session.questions
    with pytest.raises(KeyError):
        session.answer(99, True)


def test_a_question_expires_and_an_entry_answers_it():
    session, _ = played(30)
    session.report(roll(8, "voice", .7, 100))
    session.enter(roll(8, "manual", 1, 101))
    assert not session.questions
    session, _ = played(30)
    session.report(roll(8, "voice", .7, 100))
    session.report(Event(kind="accept", source="voice", confidence=.9, time=200))
    assert not session.questions


def test_a_road_that_was_heard_waits_for_its_place():
    """ "I build a road" names no place. The camera supplies it."""
    session = Session(Start(island=Island.of(Board.generate(3)), players=["Alex", "Sam", "Priya", "Jo"]))
    session.enter(Event(kind="settlement", site=session.tracker.settlement_sites(0)[5]))
    assert session.report(Event(kind="road", source="voice", confidence=.8, time=100)) == "asked"
    question = session.questions[0]
    assert question.field == "site" and set(question.options) == set(session.tracker.road_sites(0))
    site = question.options[0]
    assert session.report(Event(kind="road", seat=0, site=site, source="camera", confidence=.7, time=103)) == "confirmed"
    assert session.tracker.state.roads[site] == 0 and not session.questions


def test_the_snapshot_never_claims_to_know_rivals_cards():
    session, game = played(120, seed=5)
    shot = session.snapshot()
    assert shot["hand"] == game.state.resources[0]
    assert shot["card_counts"] == [sum(h) for h in game.state.resources]
    assert "resources" not in shot and shot["dev_cards"] == game.state.dev_cards[0]
    assert len(shot["dev_counts"]) == 4


def test_advice_follows_the_advised_seat():
    session, game = played(60)
    model = Policy("heuristic", None, trades=True)
    me = session.tracker.me
    while session.tracker.state.current_player != me:
        session.enter(Event(kind="roll", total=6))
        session.enter(Event(kind="end"))
    out = advice.advise(session.tracker, model)
    assert out["source"] == "Medium"
    assert out["moves"] or out["note"]
    session.enter(Event(kind="roll", total=2))
    out = advice.advise(session.tracker, model)
    assert out["moves"] and all(m["label"] for m in out["moves"])


def test_advice_moves_on_after_an_offer_that_nobody_took():
    session, _ = played(60)
    table = session.tracker
    while table.state.turn_player != table.me or table.state.phase.name != "PRE_ROLL":
        table.add(Event(kind="roll", total=2) if table.state.phase.name == "PRE_ROLL" else Event(kind="end"))
    table.add(Event(kind="roll", total=2))
    table.add(Event(kind="recount", seat=table.me, cards=[1, 0, 0, 0, 0]))
    offer = Event(kind="offer", seat=table.me, give=[1, 0, 0, 0, 0], take=[0, 1, 0, 0, 0])
    code = lambda: next(iter(table.view().offers), None)
    assert code() is None
    table.add(offer)
    refused = code()
    model = Policy("heuristic", None, trades=True)
    out = advice.advise(table, model)
    assert out["note"] == "If nobody takes your offer:" and table.now.offer is not None
    assert out["moves"] and all(m["kind"] != "CANCEL" and m["id"] != refused for m in out["moves"])
    table.add(Event(kind="decline", seat=table.me))
    assert advice._refused(table.view(), refused)
    dearer = next(i for i in range(advice.actions.OFFER, advice.actions.TRADE_ACTION_SPACE_SIZE)
                  if (m := advice.decode(i)).kind.name == "OFFER" and advice.bundle(m[1]) == (0, 1) and advice.bundle(m[2]) == (1, 2))
    assert advice._refused(table.view(), dearer)  # Asking for more is no better.
    out = advice.advise(table, model)
    assert not out["note"] and out["moves"] and all(m["id"] not in (refused, dearer) for m in out["moves"])
    table.add(offer)
    table.add(Event(kind="recount", seat=table.me, cards=[1, 1, 0, 0, 0]))
    site = next(e for e in range(72) if table.check(Event(kind="road", seat=table.me, site=e)).status == "ok")
    table.add(Event(kind="road", seat=table.me, site=site))
    assert table.now.offer is None  # Building means that they stopped waiting.
    table.add(Event(kind="end"))
    assert table.state.offers == ()


def test_a_plan_while_somebody_else_plays():
    session, _ = played(60)
    table = session.tracker
    while table.state.turn_player == table.me or table.state.phase.name != "PRE_ROLL":
        table.add(Event(kind="roll", total=2) if table.state.phase.name == "PRE_ROLL" else Event(kind="end"))
    before = table.save()
    out = advice.for_table(table, Policy("heuristic", None, trades=True))
    assert out["note"].startswith(table.names[table.state.turn_player]) and out["moves"]
    assert all(m["event"] is None and m["label"] != "End turn" for m in out["moves"])
    assert table.save() == before and table.state.turn_player != table.me and table.state.phase.name == "PRE_ROLL"


def test_a_table_survives_saving():
    session, _ = played(80)
    copy = Tracker.load(session.tracker.save())
    assert copy.save() == session.tracker.save()
    assert copy.state.buildings == session.tracker.state.buildings


def test_a_local_whisper_model_is_used_when_it_is_there(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    from catan.table import speech

    class Model:
        def __init__(self, folder, **options):
            assert options["local_files_only"]

        def transcribe(self, samples, **options):
            assert "Priya" in options["initial_prompt"]
            return iter([SimpleNamespace(text=" I rolled an eight.", no_speech_prob=.1, avg_logprob=-.1)]), None

    fake = ModuleType("faster_whisper")
    fake.WhisperModel = Model
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setattr(speech, "find_spec", lambda name: object())
    monkeypatch.setattr(speech.WhisperSpeech, "FOLDER", tmp_path)
    assert speech.available() != speech.WhisperSpeech.name
    (tmp_path / "model.bin").touch()
    heard = speech.load().hear(np.zeros(16000, np.float32), ["Priya"])
    assert heard.text == "I rolled an eight." and heard.confidence < SURE  # So it is asked, never recorded alone.
