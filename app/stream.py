"""WebSocket /v1/stream: sound in, text out.

Client: {"type": "auth", "key"} first (a key in the address would end up in logs). Then for each recording
{"type": "start", "language": "de" or "fa"}, binary frames of PCM16 little-endian 16 kHz mono, {"type": "stop"}.
Server: {"type": "ready", "user", "languages", "target"}; for each sentence {"type": "live", "id", "text"} again and
again with the whole text so far (once and empty in a language the live model does not know), then
{"type": "final", "id", "text", "live_text", "seconds", "terms", "language"} or {"type": "drop", "id"};
{"type": "stopped"} when everything of a recording has been sent; {"type": "error", "code"}.

Two devices of one person (rooms.py): the computer sends {"type": "target", "id", "language", "label"}, and
{"type": "target", "id": null} to give it up; all are told {"type": "target", "target"}. The phone starts with
{"type": "start", "target": true}. What comes of such a recording goes to all of the person's connections, with the
target's id as "target", and {"type": "recording", "on"} before and after it.
"""
import asyncio
import json
import logging
import time
import uuid

import numpy as np

from . import dataset, keys, rooms, store
from .live import LiveSentence
from .segmenter import Segmenter, Vad

logger = logging.getLogger(__name__)
MAX_FRAME = 64 * 1024
LAST_WORDS_SECONDS = 60  # For the sentences still on their way when a phone is gone.


class Stream:
    def __init__(self, socket, service):
        self.socket, self.service = socket, service
        self.segmenter = self.sentence = self.key = self.room = None
        self.recording, self.language, self.target = False, "de", None
        self.finals, self.outgoing = asyncio.Queue(), asyncio.Queue()

    def send(self, **event):
        """Never waits: a phone on a bad line must not hold up the computer."""
        self.outgoing.put_nowait(event)

    def tell(self, target, **event):
        """What comes of a recording: to everybody when it is for a target, else only to who recorded it."""
        if target:
            self.room.tell(**event, target=target["id"])
        else:
            self.send(**event)

    async def _write(self):
        try:
            while True:
                await self.socket.send_json(await self.outgoing.get())
        except Exception as error:  # Closed under our hands; receive() ends the connection.
            logger.info("connection gone: %s", type(error).__name__)

    async def run(self):
        await self.socket.accept()
        try:
            first = json.loads(await asyncio.wait_for(self.socket.receive_text(), 15))
            user = keys.check(first.get("key")) if first.get("type") == "auth" else None
        except (asyncio.TimeoutError, ValueError, KeyError, AttributeError, TypeError):
            user = None
        if user is None:
            await self.socket.send_json({"type": "error", "code": "unauthorized"})
            await self.socket.close(4401)
            return
        self.user = user["name"]
        self.room = rooms.enter(self.user, self)
        self.send(type="ready", user=self.user, languages=list(store.LANGUAGES), target=self.room.target)
        writer, worker = asyncio.create_task(self._write()), asyncio.create_task(self._finals())
        try:
            while True:
                message = await self.socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    await self._sound(message["bytes"])
                else:
                    await self._order(json.loads(message["text"]))
        finally:
            writer.cancel()
            rooms.leave(self.user, self)
            if self.target and self.recording:
                self._stop()
            if self.target:
                # The phone went dark right after the last word: the computer still gets the text.
                try:
                    await asyncio.wait_for(self.finals.join(), LAST_WORDS_SECONDS)
                except asyncio.TimeoutError:
                    pass
            worker.cancel()
            if self.sentence:
                self.sentence.cancel()

    async def _order(self, event):
        if event.get("type") == "start":
            self._start(event)
        elif event.get("type") == "stop" and self.recording:
            self._stop()
        elif event.get("type") == "target":
            self._aim(event)

    def _aim(self, event):
        if event.get("id") is None:
            self.room.aim(self, None)
        elif (isinstance(event["id"], str) and len(event["id"]) <= 64 and event.get("language") in store.LANGUAGES
              and isinstance(event.get("label"), str)):
            self.room.aim(self, {"id": event["id"], "language": event["language"], "label": event["label"][:120]})
        else:
            self.send(type="error", code="invalid_target")

    def _start(self, event):
        if self.recording:
            return
        if not self.service.ready:
            self.send(type="error", code="training" if self.service.training else "not_ready")
            return
        settings = store.settings()
        target = self.room.target if event.get("target") else None
        if event.get("target") and not target:
            self.send(type="error", code="no_target")
            return
        language = target["language"] if target else event.get("language", settings["language"])
        if not isinstance(language, str) or language not in store.LANGUAGES:
            self.send(type="error", code="unknown_language")
            return
        self.language, self.target = language, target
        self.segmenter = Segmenter(Vad(), settings["pause_ms"])
        self.recording = True
        if target:
            self.tell(target, type="recording", on=True)

    def _stop(self):
        self.recording = False
        self._events(self.segmenter.flush())
        self.finals.put_nowait(("stopped", self.target))

    async def _sound(self, data):
        if not self.recording or not data:
            return
        if len(data) > MAX_FRAME or len(data) % 2:
            self.send(type="error", code="invalid_audio")
            return
        self.service.touch()
        self._events(self.segmenter.feed(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768))

    def _events(self, events):
        for kind, value in events:
            if kind == "open":
                self.key = uuid.uuid4().hex
                if store.LANGUAGES[self.language]["live"]:
                    self.sentence = self._live(self.key, self.target)
                else:
                    self.tell(self.target, type="live", id=self.key, text="")  # Only that a sentence has begun.
            elif kind == "audio":
                if self.sentence:
                    self.sentence.add(value)
            elif kind == "drop":
                if self.sentence:
                    self.sentence.cancel()
                    self.sentence = None
                self.tell(self.target, type="drop", id=self.key)
            elif kind == "close":
                self.finals.put_nowait((self.key, self.sentence, value, self.language, self.target))
                self.sentence = None

    def _live(self, key, target):
        async def show(text):
            self.tell(target, type="live", id=key, text=text)
        return LiveSentence(show)

    async def _finals(self):
        """One sentence after the other, in the order they were spoken."""
        while True:
            job = await self.finals.get()
            try:
                if job[0] == "stopped":
                    if job[1]:
                        self.tell(job[1], type="recording", on=False)
                    self.send(type="stopped")
                else:
                    await self._final(*job)
            except RuntimeError as error:  # The model went away (a training began).
                logger.warning("a sentence was not written: %s", error)
                self.tell(job[4], type="drop", id=job[0])
                self.send(type="error", code="not_ready", id=job[0])
            finally:
                self.finals.task_done()

    async def _final(self, key, sentence, audio, language, target):
        begun = time.monotonic()
        live_text = await sentence.finish() if sentence else ""
        text, terms, model = await asyncio.to_thread(self.service.accurate.transcribe, audio, live_text, language)
        self.service.touch()
        if not text:
            self.tell(target, type="drop", id=key)
            return
        dataset.pending.put(key, {"audio": audio, "text": text, "live_text": live_text, "user": self.user,
                                  "model": model, "language": language})
        self.tell(target, type="final", id=key, text=text, live_text=live_text, terms=terms, language=language,
                  seconds=round(len(audio) / 16000, 2), took_ms=round((time.monotonic() - begun) * 1000))
