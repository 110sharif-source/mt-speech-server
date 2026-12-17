"""Stands in for vLLM's realtime server: the same events; it "hears" one word of WORDS per half second of sound."""
import asyncio
import base64
import http
import json
import sys

import websockets

WORDS = "der patient kam zur colezystektomi in unsere klinik und war danach beschwerdefrei".split()


async def handle(socket):
    await socket.send(json.dumps({"type": "session.created", "id": "sess-1", "created": 0}))
    model = started = False
    count = said = 0
    async for message in socket:
        event = json.loads(message)
        if event["type"] == "session.update":
            model = event["model"] == "live"
        elif event["type"] == "input_audio_buffer.commit" and not event.get("final"):
            if not model:
                await socket.send(json.dumps({"type": "error", "error": "x", "code": "model_not_validated"}))
            started = model
        elif event["type"] == "input_audio_buffer.append":
            count += len(base64.b64decode(event["audio"])) // 2
            while started and said < min(len(WORDS), count // 8000):
                await socket.send(json.dumps({"type": "transcription.delta", "delta": WORDS[said] + " "}))
                said += 1
        elif event.get("final"):
            await socket.send(json.dumps({"type": "transcription.done", "text": " ".join(WORDS[:said]),
                                          "usage": {}}))


def health(connection, request):
    if request.path == "/health":
        return connection.respond(http.HTTPStatus.OK, "OK\n")


async def main(port):
    async with websockets.serve(handle, "127.0.0.1", port, process_request=health):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
