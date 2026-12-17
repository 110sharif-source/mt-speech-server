"""The whole server on this computer: real small Whisper, real training, a fake live model (tests/fake_live.py).

    python tests/end_to_end.py FOLDER_WITH_WAVS     (NN.wav, 16 kHz mono, and sentences.txt, one line for each)

Downloads Whisper tiny once, into the folder DATA_ROOT (default: FOLDER/../data).
"""
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
WAVS = Path(sys.argv[1]).resolve()
BASE, KEY = "http://127.0.0.1:8099", "test-admin-key"
ENV = {**os.environ, "DATA_ROOT": os.environ.get("DATA_ROOT", str(WAVS.parent / "data")), "PYTHONUTF8": "1",
       "ADMIN_KEY_SHA256": hashlib.sha256(KEY.encode()).hexdigest(), "LIVE_EXTERNAL": "127.0.0.1:8098",
       "WHISPER_REPO": "Systran/faster-whisper-tiny", "TRAIN_REPO": "openai/whisper-tiny", "WHISPER_DEVICE": "cpu",
       "WHISPER_COMPUTE": "int8", "TRAIN_QUANTIZATION": "int8"}


def api(method, path, body=None, key=KEY):
    request = urllib.request.Request(BASE + path, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        return {"status": error.code, **json.loads(error.read())}


def start():
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8099", "--no-access-log"],
                               cwd=ROOT, env=ENV)
    for _ in range(300):
        time.sleep(1)
        try:
            state = api("GET", "/health")
        except OSError:
            continue
        if state["ready"]:
            return process
        assert "error" not in state["models"].values(), state
    raise SystemExit("not ready")


async def speak(files, pace=1.0, key=KEY):
    """One recording; returns its events with the time since the first sound."""
    events = []
    async with websockets.connect(BASE.replace("http", "ws") + "/v1/stream") as socket:
        await socket.send(json.dumps({"type": "auth", "key": key}))
        first = json.loads(await socket.recv())
        if first["type"] != "ready":
            return [first]
        await socket.send(json.dumps({"type": "start"}))
        begun = time.monotonic()

        async def listen():
            async for message in socket:
                event = json.loads(message)
                events.append({**event, "at": round(time.monotonic() - begun, 2)})
                if event["type"] == "stopped":
                    return
        listener = asyncio.create_task(listen())
        for file in files:
            with wave.open(str(file)) as source:
                sound = source.readframes(source.getnframes()) + bytes(32000)
            for position in range(0, len(sound), 2560):
                await socket.send(sound[position:position + 2560])
                await asyncio.sleep(.08 * pace)
        await socket.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(listener, 120)
    return events


def finals(events):
    return [event for event in events if event["type"] == "final"]


def main():
    sentences = (WAVS / "sentences.txt").read_text(encoding="utf-8").splitlines()
    files = [WAVS / f"{number:02d}.wav" for number in range(len(sentences))]
    fake = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_live.py"), "8098"])
    server = start()
    try:
        assert api("GET", "/v1/glossary", key="wrong")["status"] == 401
        assert asyncio.run(speak([], key="wrong"))[0]["code"] == "unauthorized"

        events = asyncio.run(speak(files[:3]))
        first = next(e for e in events if e["type"] == "live")
        print("first live text after", first["at"], "s;", sum(e["type"] == "live" for e in events), "live updates")
        done = finals(events)
        assert len(done) == 3 and events[-1]["type"] == "stopped"
        for event, correct in zip(done, sentences):
            print(f"  final at {event['at']} s, took {event['took_ms']} ms: {event['text']!r}  <- {correct!r}")

        print("glossary works at once:")
        before = finals(asyncio.run(speak(files[:1], 0.2)))[0]["text"]
        api("POST", "/v1/glossary", {"terms": ["Cholezystektomie"]})
        after = finals(asyncio.run(speak(files[:1], 0.2)))[0]
        print("  before:", before, "\n  after: ", after["text"], after["terms"])
        assert after["terms"] == ["Cholezystektomie"]
        api("POST", "/v1/replacements", {"from": "Patient", "to": "PATIENT"})
        assert "PATIENT" in finals(asyncio.run(speak(files[:1], 0.2)))[0]["text"]
        api("DELETE", "/v1/replacements?source=Patient")

        assert api("POST", "/v1/training", {})["status"] == 409
        phone = api("POST", "/v1/keys", {"name": "Phone"})["key"]
        for file, correct in zip(files, sentences):
            found = finals(asyncio.run(speak([file], 0.05, phone)))
            assert len(found) == 1, (file, found)
            assert api("PUT", "/v1/corrections/" + found[0]["id"], {"text": correct}, phone)["correction"]
        saved = api("GET", "/v1/corrections")
        print("corrections:", len(saved["corrections"]), "train", saved["train"], "test", saved["test"])
        assert api("POST", "/v1/training", {}, phone)["status"] == 403

        print("training:", api("POST", "/v1/training", {"epochs": 6})["id"])
        while (job := api("GET", "/v1/training")["training"])["state"] in ("preparing", "training", "evaluating"):
            time.sleep(3)
        print(json.dumps(job, indent=1))
        assert job["state"] in ("activated", "kept_old"), job
        versions = api("GET", "/v1/models")["versions"]
        assert versions[1]["active"] == (job["state"] == "activated") and versions[1]["evaluation"]["new"]
        print("after training:", finals(asyncio.run(speak(files[:1], 0.2)))[0]["text"])

        server.terminate()
        server.wait(30)
        server = start()
        state = api("GET", "/health")
        print("after a restart:", state["accurate_version"], len(api("GET", "/v1/corrections")["corrections"]),
              "corrections,", len(api("GET", "/v1/glossary")["terms"]), "term")
        assert state["accurate_version"] == next(v["version"] for v in versions if v["active"])
        print("ALL GOOD")
    finally:
        server.terminate()
        fake.terminate()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
