"""The web side of table mode.

A table is private to whoever holds its token. The token travels in a header, or in the first message of a socket, never
in an address. Pictures and sound stay in memory. They reach the disk only while a person has switched that on.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
import json
import logging
from pathlib import Path
import re
import secrets
from threading import RLock
from time import time
from typing import Any, Literal
import wave

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from catan.table import advice, speech, talk
from catan.table.events import Event
from catan.table.session import Session
from catan.table.tracker import Island, Rejected, Start, Tracker

BIGGEST = 12_000_000  # Bytes of one photo.
SOMETIMES = 20.  # Seconds between photos kept for measuring while nothing happens.
SIDE = 6000  # Pixels.
SWITCHED_OFF = 4001  # Closes the socket of a camera or microphone that may not report.
Sensor = Literal["camera", "voice"]


def same_site(headers: Any) -> bool:
    """Other websites open in the same browser may not talk to a table."""
    origin = headers.get("origin")
    return not origin or re.sub(r"^https?://", "", origin) == headers.get("host")


def guard(request: Request) -> None:
    if not same_site(request.headers):
        raise HTTPException(403, "Open the table from its own page")


class NewTable(BaseModel):
    start: Start


class Entry(BaseModel):
    event: Event
    force: bool = False


class Answer(BaseModel):
    id: int
    yes: bool
    value: int | list[int] | None = None


class Correction(BaseModel):
    index: int = Field(ge=0)
    event: Event | None = None


class Media(BaseModel):
    keep: bool


class Mode(BaseModel):
    auto: bool
    agreed: bool = False  # Everyone at the table agreed to camera and microphone.
    off: Sensor | None = None  # In Automatic, only this one goes off.


class Words(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    speaker: int | None = Field(default=None, ge=0, le=3)


class Table:
    def __init__(self, key: str, token: str, session: Session, folder: Path):
        self.key, self.token, self.session, self.folder = key, token, session, folder
        self.lock = RLock()
        self.keep_media = False
        self.kept = 0.  # When the last photo was stored.
        self.auto = False  # Manual: no camera or microphone may report, whatever is still on its way.
        self.agreed = False  # Asked once per game.
        self.epoch: dict[Sensor, int] = {"camera": 0, "voice": 0}  # Rises when one goes off. Older reports are dropped.
        self.sockets: dict[Sensor, set[WebSocket]] = {"camera": set(), "voice": set()}
        self.listeners: set[asyncio.Event] = set()
        self.watcher: Any = None
        self.look: dict | None = None
        self.advice: tuple[int, dict] | None = None

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.session.snapshot(), id=self.key, live={k: bool(v) for k, v in self.sockets.items()},
                        auto=self.auto, agreed=self.agreed, keep_media=self.keep_media, look=self.look)

    def switch(self, choice: Mode) -> set[Sensor]:
        """Change between manual and automatic input. Returns the sensors that have to stop. The game stays as it is."""
        with self.lock:
            if choice.auto and not (self.agreed or choice.agreed):
                raise ValueError("Everyone at the table has to agree first")
            self.agreed |= choice.agreed
            self.auto = choice.auto
            off: set[Sensor] = {choice.off} if choice.auto and choice.off else set() if choice.auto else {"camera", "voice"}
            for kind in off:
                self.epoch[kind] += 1
            if "camera" in off:
                self.watcher = self.look = None
            self.session.quiet(off)
            return off

    def save(self) -> None:
        with self.lock:
            data = self.session.tracker.save()
        if not self.keep_media:
            for event in data["log"]:
                event["heard"] = None  # Not even the words of what people said.
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{self.key}.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps(dict(token=self.token, saved=time(), agreed=self.agreed, **data)), encoding="utf-8")
        part.replace(path)

    def keep(self, kind: str, suffix: str, write: Callable[[Path], object], note: dict) -> None:
        """Store one picture or recording beside what the table knew then, if the person allowed it."""
        if not self.keep_media:
            return
        folder = self.folder / "media" / self.key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{int(time() * 1000)}-{kind}{suffix}"
        write(path)
        path.with_suffix(".json").write_text(json.dumps(dict(note, entries=len(self.session.tracker.log))), encoding="utf-8")


def picture(data: bytes) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        raise HTTPException(503, "The camera needs OpenCV: pip install catan[table]")
    if not 100 < len(data) <= BIGGEST:
        raise HTTPException(413, "Send one photo of at most 12 MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 120 or max(image.shape[:2]) > SIDE:
        raise HTTPException(400, "That is not a photo I can read")
    return image


def ready() -> dict:
    """What this computer can do."""
    try:
        import cv2  # noqa: F401
        from catan.table.vision.read import MODELS
        camera = all((MODELS / f"{n}.onnx").is_file() for n in ("locator", "reader", "dice"))
    except ImportError:
        camera = False
    return dict(camera=camera, speech=speech.available(), expert=bool(advice.candidates()))


def read_island(data: bytes) -> dict:
    image = picture(data)  # First, because it explains a missing OpenCV.
    from catan.table.vision import read
    try:
        reading = read.look(image)
    except read.Missing as error:
        raise HTTPException(503, str(error))
    if reading is None:
        return dict(refused=dict(status="impossible", field="", options=[], reason=(
            "I cannot find a whole island in that photo. Try from higher up, with every tile in the picture.")))
    guess = read.island(reading)
    colors = read.colors_seen(reading)
    seats = [c for c, _ in colors[:4]]
    coast = [k for k, h in enumerate(guess.harbors) if h >= 0]
    from catan.engine.board import COAST
    return dict(resources=guess.resources, numbers=guess.numbers, harbors=[guess.harbors[k] for k in coast],
                harbor_edges=[COAST[k] for k in coast], robber=guess.robber, doubt_tiles=guess.doubt_tiles,
                doubt_edges=[COAST[k] for k in guess.doubt_harbors], colors=colors, fit=round(reading.fit, 3),
                pieces=dict(read.pieces(reading, seats), colors=seats) if seats else None)


def routes(folder: Path, dist: Path, recogniser: Callable[[], speech.Recogniser] = speech.load) -> APIRouter:
    tables: dict[str, Table] = {}
    ears: dict[str, Any] = {"one": None, "users": 0}

    def restore() -> None:
        for path in sorted(folder.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:20]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                tracker = Tracker.load(data)
                table = Table(path.stem, data["token"], Session(tracker.start, tracker), folder)
                table.agreed = data.get("agreed", False)
                tables[path.stem] = table
            except Exception:
                logging.exception("Could not open the saved table %s", path.name)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(restore)
        yield
        if ears["one"]:
            ears["one"].close()

    router = APIRouter(lifespan=lifespan)
    api = APIRouter(prefix="/api/table", dependencies=[Depends(guard)])

    @router.get("/table", include_in_schema=False)
    def page() -> FileResponse:
        if not (dist / "index.html").is_file():
            raise HTTPException(503, "Run npm run build in web first")
        return FileResponse(dist / "index.html", headers={
            "X-Frame-Options": "DENY", "Permissions-Policy": "camera=(self), microphone=(self)"})

    def find(key: str, x_table: str = Header(default="")) -> Table:
        table = tables.get(key)
        if table is None or not secrets.compare_digest(table.token.encode(), x_table.encode()):
            raise HTTPException(404, "This table is not open here")
        return table

    async def changed(table: Table) -> dict:
        await asyncio.to_thread(table.save)
        return await tell(table)

    async def tell(table: Table) -> dict:
        for listener in list(table.listeners):
            listener.set()
        return await asyncio.to_thread(table.snapshot)

    async def attempt(table: Table, work: Callable[[], Any]) -> tuple[dict, Any]:
        """Run one change under the lock. Returns the table as it is then, and what ``work`` returned."""
        def run() -> tuple[dict | None, Any]:
            with table.lock:
                try:
                    return None, work()
                except Rejected as error:
                    # The rules ask back all the time, so this is an answer and not an error.
                    v = error.verdict
                    return dict(refused=dict(status=v.status, reason=v.reason, field=v.field, options=v.options)), None
                except (KeyError, IndexError) as error:
                    raise HTTPException(410, str(error.args[0]) if error.args else "That is gone")
                except ValidationError:
                    raise HTTPException(422, "That entry is not complete")
                except ValueError as error:
                    raise HTTPException(400, str(error))

        refused, result = await asyncio.to_thread(run)
        return refused or await changed(table), result

    @api.get("/ready")
    def capabilities() -> dict:
        return ready()

    @api.post("")
    async def create(new: NewTable) -> dict:
        if len(tables) >= 40:
            oldest = min((t for t in tables.values() if not t.listeners), key=lambda t: t.session.rev, default=None)
            if oldest is None:
                raise HTTPException(503, "Too many tables are open")
            del tables[oldest.key]
        try:
            session = await asyncio.to_thread(Session, new.start)
        except ValueError as error:
            raise HTTPException(400, str(error))
        table = Table(secrets.token_hex(4), secrets.token_urlsafe(24), session, folder)
        tables[table.key] = table
        return dict(token=table.token, **await changed(table))

    @api.post("/check")
    def check(new: NewTable) -> dict:
        """Validation already ran. These are only unusual counts."""
        return {"warnings": new.start.island.warnings()}

    @api.post("/check-island")
    def check_island(island: Island) -> dict:
        return {"warnings": island.warnings()}

    @api.post("/photo")
    async def photo(request: Request) -> dict:
        """Read the island from one photo. The photo is not kept."""
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > BIGGEST:
                raise HTTPException(413, "Send one photo of at most 12 MB")
        return await asyncio.to_thread(read_island, bytes(data))

    @api.get("/{key}")
    def read(table: Table = Depends(find)) -> dict:
        return table.snapshot()

    @api.get("/{key}/advice")
    async def advise(table: Table = Depends(find)) -> dict:
        def compute() -> dict:
            with table.lock:
                rev, tracker = table.session.rev, table.session.tracker
                if table.advice and table.advice[0] == rev:
                    return table.advice[1]
                frozen = Tracker.__new__(Tracker)
                frozen.__dict__.update(tracker.__dict__, now=tracker.now.copy(), log=list(tracker.log))
            result = dict(advice.for_table(frozen), rev=rev)
            with table.lock:
                table.advice = rev, result
            return result
        return await asyncio.to_thread(compute)

    @api.post("/{key}/enter")
    async def enter(entry: Entry, table: Table = Depends(find)) -> dict:
        event = entry.event.model_copy(update=dict(source="manual", confidence=1., also=[], implied=False, time=0.))
        return (await attempt(table, lambda: table.session.enter(event, entry.force)))[0]

    @api.post("/{key}/answer")
    async def answer(reply: Answer, table: Table = Depends(find)) -> dict:
        return (await attempt(table, lambda: table.session.answer(reply.id, reply.yes, reply.value)))[0]

    @api.post("/{key}/undo")
    async def undo(table: Table = Depends(find)) -> dict:
        return (await attempt(table, table.session.undo))[0]

    @api.post("/{key}/redo")
    async def redo(table: Table = Depends(find)) -> dict:
        return (await attempt(table, table.session.redo))[0]

    @api.post("/{key}/correct")
    async def correct(change: Correction, table: Table = Depends(find)) -> dict:
        """``review`` lists later entries that fit badly now."""
        event = change.event and change.event.model_copy(update=dict(source="manual", confidence=1.))
        answer, review = await attempt(table, lambda: table.session.correct(change.index, event))
        return dict(answer, review=review or [])

    @api.post("/{key}/say")
    async def say(words: Words, table: Table = Depends(find)) -> dict:
        """Typed table talk takes the same road as heard talk, but the words are certain."""
        heard = await asyncio.to_thread(understand, table, words.text, words.speaker, 1., True)
        return dict(await changed(table), heard=heard)

    @api.post("/{key}/media")
    async def media(choice: Media, table: Table = Depends(find)) -> dict:
        table.keep_media = choice.keep
        return await tell(table)

    @api.post("/{key}/mode")
    async def mode(choice: Mode, table: Table = Depends(find)) -> dict:
        """Switch between manual and automatic input, for every device at this table."""
        try:
            off = await asyncio.to_thread(table.switch, choice)
        except ValueError as error:
            raise HTTPException(409, str(error))
        for kind in off:
            closing, table.sockets[kind] = table.sockets[kind], set()
            for socket in closing:
                with suppress(RuntimeError, WebSocketDisconnect):
                    await socket.close(SWITCHED_OFF)
        return await changed(table)

    def understand(table: Table, text: str, speaker: int | None, confidence: float, typed: bool = False) -> list[dict]:
        with table.lock:
            t = table.session.tracker
            if speaker is not None and speaker >= len(t.names):
                speaker = None
            found = talk.events(text, t, speaker, confidence, typed)
            return [dict(text=t.describe(e), result=table.session.report(e)) for e in found]

    # ---- Live camera and microphone --------------------------------------------------------------------------------

    @router.websocket("/api/table/{key}/live")
    async def live(socket: WebSocket, key: str) -> None:
        await socket.accept()
        table = tables.get(key)
        try:
            hello = json.loads(await asyncio.wait_for(socket.receive_text(), 10))
            role, token = str(hello["role"]), str(hello["token"])
        except (KeyError, TypeError, ValueError, asyncio.TimeoutError, WebSocketDisconnect):
            table = None
            role = token = ""
        if (table is None or not same_site(socket.headers) or role not in ("screen", "camera", "voice")
                or not secrets.compare_digest(table.token.encode(), token.encode())):
            await socket.close(4004)
            return
        try:
            await dict(screen=screen, camera=camera, voice=voice)[role](socket, table)
        except (WebSocketDisconnect, RuntimeError):
            pass

    async def screen(socket: WebSocket, table: Table) -> None:
        news = asyncio.Event()
        news.set()
        table.listeners.add(news)

        async def push() -> None:
            while True:
                await news.wait()
                news.clear()
                await socket.send_json(await asyncio.to_thread(table.snapshot))

        sender = asyncio.create_task(push())
        try:
            while True:
                await socket.receive_text()
        finally:
            sender.cancel()
            table.listeners.discard(news)

    @asynccontextmanager
    async def sensing(socket: WebSocket, table: Table, kind: Sensor) -> AsyncIterator[int]:
        """Admits a sensor in Automatic only. Yields the epoch in which its reports count."""
        with table.lock:
            auto, epoch = table.auto, table.epoch[kind]
            if auto and kind == "camera" and not table.sockets["camera"]:
                table.watcher = None  # Whatever happened without the camera is compared with the log first.
        if not auto:
            await socket.close(SWITCHED_OFF)
            raise WebSocketDisconnect(SWITCHED_OFF)
        table.sockets[kind].add(socket)
        await tell(table)
        try:
            yield epoch
        finally:
            table.sockets[kind].discard(socket)
            if kind == "camera" and not table.sockets["camera"]:
                table.look = None
            await tell(table)

    async def camera(socket: WebSocket, table: Table) -> None:
        """One JPEG per message. The answer asks for the next one, so a slow computer never falls behind."""
        def see(data: bytes, epoch: int) -> tuple[dict, bool] | None:
            image = picture(data)
            from catan.table.vision import read, watch
            with table.lock:
                if table.epoch["camera"] != epoch:
                    return None
                if table.watcher is None:
                    colors = table.session.tracker.start.colors or list(read.COLORS[:len(table.session.tracker.names)])
                    table.watcher = watch.Watcher(colors)
                watcher = table.watcher
            still, reading = watcher.still(image), read.look(image)
            with table.lock:
                if table.epoch["camera"] != epoch:
                    return None  # Switched off while this picture was being read.
                look = watcher.judge(reading, table.session.tracker, still, image.shape[:2])
                results = [table.session.report(e) for e in look.events]
                asked = {(q.event.kind, q.event.site if q.event.site is not None else q.event.tile)
                         for q in table.session.questions}
                table.look = dict(found=look.found, still=look.still, fit=look.fit, outline=look.outline, dice=look.dice,
                                  covered=look.covered, other=look.other, compared=look.compared,
                                  waiting=look.waiting, differences=[
                                      dict(text=d.text, index=d.index, event=d.event and dict(
                                          kind=d.event.kind, seat=d.event.seat, site=d.event.site, tile=d.event.tile))
                                      for d in look.differences if d.event is None or
                                      (d.event.kind, d.event.site if d.event.site is not None else d.event.tile) not in asked])
            if results or (look.found and still and time() - table.kept > SOMETIMES):
                table.kept = time()
                table.keep("photo", ".jpg", lambda p: p.write_bytes(data), dict(events=[e.model_dump() for e in look.events]))
            return table.look, bool(results)

        async with sensing(socket, table, "camera") as epoch:
            while True:
                data = await socket.receive_bytes()
                try:
                    seen = await asyncio.to_thread(see, data, epoch)
                except HTTPException as error:
                    await socket.send_json({"error": error.detail})
                    if error.status_code == 503:
                        return
                    continue
                if seen is None:
                    return
                look, news = seen
                if news:
                    await changed(table)
                await socket.send_json(look)

    async def listen() -> speech.Recogniser:
        ears["users"] += 1
        if ears["one"] is None:
            ears["one"] = await asyncio.to_thread(recogniser)
        return ears["one"]

    async def voice(socket: WebSocket, table: Table) -> None:
        """16-bit samples at 16 kHz, or a JSON note that names the speaker."""
        try:
            ear = await listen()
        except Exception as error:
            ears["users"] -= 1
            await socket.send_json({"error": str(error)})
            return
        cutter, speaker = speech.Segmenter(), None

        def hear(sound: np.ndarray, who: int | None, epoch: int) -> dict | None:
            heard = ear.hear(sound, table.session.tracker.names)
            if heard is None:
                return None
            with table.lock:
                if table.epoch["voice"] != epoch:
                    return None  # Switched off while these words were being understood.
                found = understand(table, heard.text, who, heard.confidence)

            def write(path: Path) -> None:
                with wave.open(str(path), "wb") as f:
                    f.setparams((1, 2, speech.RATE, 0, "NONE", ""))
                    f.writeframes((sound * 32767).astype("<i2").tobytes())

            table.keep("talk", ".wav", write, dict(heard=heard.text, found=found))
            return dict(text=heard.text, confidence=round(heard.confidence, 2), found=found)

        try:
            async with sensing(socket, table, "voice") as epoch:
                await socket.send_json({"ready": ear.name})
                while True:
                    message = await socket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if message.get("text"):
                        try:
                            who = json.loads(message["text"]).get("speaker")
                        except (ValueError, AttributeError):
                            continue
                        speaker = who if isinstance(who, int) and 0 <= who < len(table.session.tracker.names) else None
                        continue
                    data = message.get("bytes") or b""
                    if len(data) > 200_000:
                        continue
                    samples = np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype(np.float32) / 32768
                    for sound in cutter.feed(samples):
                        result = await asyncio.to_thread(hear, sound, speaker, epoch)
                        if result:
                            await socket.send_json(result)
                            if result["found"]:
                                await changed(table)
        finally:
            ears["users"] -= 1
            if not ears["users"] and ears["one"]:
                ears["one"].close()
                ears["one"] = None

    router.include_router(api)
    return router
