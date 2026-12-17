"""WebSocket /v1/stream: sound in, text out.

Client: {"type": "auth", "key"} first (a key in the address would end up in logs), then for each recording
{"type": "start", "language": "de" or "fa"}, binary frames of PCM16 little-endian 16 kHz mono, {"type": "stop"}.
Server: {"type": "ready", "user", "languages"}; for each sentence {"type": "live", "id", "text"} again and again with
the whole text so far (once and empty in a language the live model does not know), then {"type": "final", "id", "text", "live_text", "seconds", "terms", "language"} or
{"type": "drop", "id"};
{"type": "stopped"} when everything of a recording has been sent; {"type": "error", "code"}.
"""
import asyncio
import json
import logging
import time
import uuid

import numpy as np
from starlette.websockets import WebSocketDisconnect

from . import dataset, keys, store
from .live import LiveSentence
from .segmenter import Segmenter, Vad

logger = logging.getLogger(__name__)
MAX_FRAME = 64 * 1024


class Stream:
    def __init__(self, socket, service):
        self.socket, self.service = socket, service
        self.segmenter = self.sentence = self.key = None
        self.recording, self.language = False, "de"
        self.finals = asyncio.Queue()
        self.sending = asyncio.Lock()

    async def send(self, **event):
        async with self.sending:
            await self.socket.send_json(event)

    async def run(self):
        await self.socket.accept()
        try:
            first = json.loads(await asyncio.wait_for(self.socket.receive_text(), 15))
            user = keys.check(first.get("key")) if first.get("type") == "auth" else None
        except (asyncio.TimeoutError, ValueError, KeyError, AttributeError, TypeError):
            user = None
        if user is None:
            await self.send(type="error", code="unauthorized")
            await self.socket.close(4401)
            return
        self.user = user["name"]
        await self.send(type="ready", user=self.user, languages=list(store.LANGUAGES))
        worker = asyncio.create_task(self._finals())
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
            worker.cancel()
            if self.sentence:
                self.sentence.cancel()

    async def _order(self, event):
        if event.get("type") == "start":
            if not self.service.ready:
                await self.send(type="error", code="training" if self.service.training else "not_ready")
                return
            settings = store.settings()
            language = event.get("language", settings["language"])
            if not isinstance(language, str) or language not in store.LANGUAGES:
                await self.send(type="error", code="unknown_language")
                return
            self.language = language
            self.segmenter = Segmenter(Vad(), settings["pause_ms"])
            self.recording = True
        elif event.get("type") == "stop" and self.recording:
            self.recording = False
            await self._events(self.segmenter.flush())
            self.finals.put_nowait(None)

    async def _sound(self, data):
        if not self.recording or not data:
            return
        if len(data) > MAX_FRAME or len(data) % 2:
            await self.send(type="error", code="invalid_audio")
            return
        self.service.touch()
        await self._events(self.segmenter.feed(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768))

    async def _events(self, events):
        for kind, value in events:
            if kind == "open":
                self.key = uuid.uuid4().hex
                if store.LANGUAGES[self.language]["live"]:
                    self.sentence = self._live(self.key)
                else:
                    await self.send(type="live", id=self.key, text="")  # Only that a sentence has begun.
            elif kind == "audio":
                if self.sentence:
                    self.sentence.add(value)
            elif kind == "drop":
                if self.sentence:
                    self.sentence.cancel()
                    self.sentence = None
                await self.send(type="drop", id=self.key)
            elif kind == "close":
                self.finals.put_nowait((self.key, self.sentence, value, self.language))
                self.sentence = None

    def _live(self, key):
        async def show(text):
            await self.send(type="live", id=key, text=text)
        return LiveSentence(show)

    async def _finals(self):
        """One sentence after the other, in the order they were spoken."""
        while True:
            job = await self.finals.get()
            try:
                if job is None:
                    await self.send(type="stopped")
                else:
                    await self._final(*job)
            except (WebSocketDisconnect, RuntimeError) as error:
                logger.warning("a sentence was not delivered: %s", type(error).__name__)
                if job is not None:
                    await self.send(type="error", code="not_ready", id=job[0])

    async def _final(self, key, sentence, audio, language):
        begun = time.monotonic()
        live_text = await sentence.finish() if sentence else ""
        text, terms, model = await asyncio.to_thread(self.service.accurate.transcribe, audio, live_text,
                                                     language)
        self.service.touch()
        if not text:
            await self.send(type="drop", id=key)
            return
        dataset.pending.put(key, {"audio": audio, "text": text, "live_text": live_text, "user": self.user,
                                  "model": model, "language": language})
        await self.send(type="final", id=key, text=text, live_text=live_text, terms=terms,
                        language=language,
                        seconds=round(len(audio) / 16000, 2), took_ms=round((time.monotonic() - begun) * 1000))
