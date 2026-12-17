"""Everything that needs no model: python -m pytest tests (DATA_ROOT is a folder of its own)."""
import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import urllib.error
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("DATA_ROOT", tempfile.mkdtemp(prefix="speech-test-"))
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "control")]

from app import accurate, dataset, evaluate, glossary, keys, power, store, stream  # noqa: E402
from app.segmenter import WINDOW, Segmenter  # noqa: E402
import podctl  # noqa: E402

store.prepare()


@pytest.fixture(autouse=True)
def empty():
    for path in [*store.CONFIG.glob("*.json"), *store.AUDIO.glob("*"), store.METADATA]:
        path.unlink(missing_ok=True)


def words(text):
    return len(text.split())


def test_the_heard_term_comes_first_and_the_budget_holds():
    glossary.add([f"Fachwort{i}" for i in range(300)] + ["Cholezystektomie", "Sigmadivertikulitis"])
    glossary.add([{"term": "Wichtig", "priority": True}] + [f"Neu{i}" for i in range(50)])
    chosen = glossary.select("der patient kam zur cole zystektomi", words, budget=20)
    assert chosen[:2] == ["Cholezystektomie", "Wichtig"]
    assert len(chosen) == 20


def test_terms_are_updated_not_doubled():
    glossary.add(["Ileus"])
    glossary.add([{"term": "ileus", "priority": True}])
    assert [(t["term"], t["priority"]) for t in glossary.terms()] == [("ileus", True)]
    assert glossary.remove("ILEUS") and not glossary.remove("Ileus")
    with pytest.raises(ValueError):
        glossary.add([" "])


def test_replacements_take_whole_words_once():
    glossary.set_replacement("CT", "Computertomographie")
    glossary.set_replacement("Computertomographie", "falsch")
    assert glossary.apply_replacements("Das ct, nicht CTG.") == "Das Computertomographie, nicht CTG."


def wait(number, text="Satz", user="a", language="de"):
    key = f"{number:032x}"
    dataset.pending.put(key, {"audio": np.zeros(1600, dtype=np.float32), "text": text, "live_text": "", "user": user,
                              "model": "base", "language": language})
    return key


def test_about_15_percent_are_test_sentences_and_stay_so():
    for number in range(100):
        dataset.save_correction(wait(number), f"Satz Nummer {number}", "a")
    sets = {row["id"]: row["set"] for row in dataset.rows()}
    assert 14 <= sum(value == "test" for value in sets.values()) <= 16
    tested = next(key for key, value in sets.items() if value == "test")
    assert dataset.save_correction(tested, "Ganz anders", "a")["set"] == "test"
    train, test = dataset.training_sets(dataset.rows(), "de")
    assert not {r["id"] for r in train} & {r["id"] for r in test}


def test_the_same_text_is_never_learned_and_examined():
    for number in range(4):
        dataset.save_correction(wait(number), f"Satz {number}", "a")
    assert dataset.save_correction(wait(9), "satz 3.", "a")["set"] == "test"
    # A training sentence that is later given a test sentence's text is left out of the training.
    dataset.save_correction(f"{0:032x}", "Satz 3", "a")
    assert len(dataset.training_sets(dataset.rows(), "de")[0]) == 2


def test_only_the_speaker_or_an_admin_corrects():
    key = wait(1, user="a")
    with pytest.raises(KeyError):
        dataset.save_correction(key, "x", "b")
    assert dataset.save_correction(key, "x", "owner", admin=True)["user"] == "a"
    with pytest.raises(KeyError):
        dataset.save_correction("../../etc", "x", "a")
    assert dataset.delete(key) and not list(store.AUDIO.glob("*"))


def test_keys(monkeypatch):
    monkeypatch.setenv("ADMIN_KEY_SHA256", keys.fingerprint("chef"))
    assert keys.check("chef")["admin"] and keys.check("") is None and keys.check("falsch") is None
    key = keys.create("Phone")
    assert keys.check(key) == {"name": "Phone", "admin": False}
    assert key not in (store.CONFIG / "api_keys.json").read_text()
    assert keys.remove("Phone") and keys.check(key) is None


def test_error_rates():
    assert evaluate.rates([("Der Patient ist stabil.", "der patient ist stabil")]) == {"wer": 0, "cer": 0}
    assert evaluate.rates([("eins zwei drei vier", "eins zwo drei vier")])["wer"] == 0.25


def test_each_language_has_its_own_glossary_and_training_data():
    glossary.add(["Ileus"])
    glossary.add(["کوله‌سیستکتومی"], "fa")
    glossary.set_replacement("سی تی", "سی‌تی اسکن", "fa")
    assert [t["term"] for t in glossary.terms()] == ["Ileus"] and not glossary.replacements()
    assert glossary.select("", words, language="fa") == ["کوله‌سیستکتومی"]
    assert glossary.apply_replacements("سی تی شکم", "fa") == "سی‌تی اسکن شکم"
    with pytest.raises(ValueError):
        glossary.terms("../x")
    for number in range(12):
        dataset.save_correction(wait(number), f"Satz {number}", "a")
        dataset.save_correction(wait(100 + number, language="fa"), f"جملهٔ {number}", "a")
    for language in ("de", "fa"):
        train, test = dataset.training_sets(dataset.rows(), language)
        assert len(train) + len(test) == 12 and len(test) == 2
        assert {r["language"] for r in train + test} == {language}
    row = dict(dataset.rows()[0])
    del row["language"]  # As saved before there were two.
    assert dataset.language_of(row) == "de"


class FakeWhisper:
    class hf_tokenizer:
        @staticmethod
        def encode(text, add_special_tokens):
            return type("E", (), {"ids": text.split()})

    def __init__(self, text):
        self.text, self.calls = text, []

    def transcribe(self, audio, **options):
        self.calls.append(options)
        return [type("S", (), {"text": self.text})], None


def test_persian_is_heard_as_persian():
    model = FakeWhisper(" بيمار با كوله سیستکتومی")
    settings = {**store.settings(), "language": "fa"}
    assert accurate.decode(model, None, "", settings)[0] == "بیمار با کوله سیستکتومی"
    assert len(model.calls) == 1 and model.calls[0]["language"] == "fa"
    assert model.calls[0]["initial_prompt"] == settings["initial_prompt_fa"]
    # More terms than fit: what is heard first says which ones go along.
    glossary.add(["کوله‌سیستکتومی"] + [f"واژهٔ{i}" for i in range(300)], "fa")
    _, terms = accurate.decode(model, None, "", settings)
    assert len(model.calls) == 3 and model.calls[1]["hotwords"] is None and terms[0] == "کوله‌سیستکتومی"


def test_german_goes_to_the_live_model_and_persian_does_not(monkeypatch):
    started = []

    class Live:
        def __init__(self, on_text):
            started.append(self)

        def add(self, samples):
            pass

        def cancel(self):
            pass

        async def finish(self):
            return "vorläufig"

    class Socket:
        def __init__(self, orders):
            self.orders, self.sent, self.done = orders, [], asyncio.Event()

        async def accept(self):
            pass

        async def receive_text(self):
            return json.dumps({"type": "auth", "key": "chef"})

        async def receive(self):
            if self.orders:
                return self.orders.pop(0)
            await self.done.wait()
            return {"type": "websocket.disconnect"}

        async def send_json(self, event):
            self.sent.append(event)
            if event["type"] in ("stopped", "error"):
                self.done.set()

    class Service:
        ready, training = True, False

        class accurate:
            @staticmethod
            def transcribe(audio, live_text, language):
                return f"{language}:{live_text}", [], "base"

        def touch(self):
            pass

    monkeypatch.setenv("ADMIN_KEY_SHA256", keys.fingerprint("chef"))
    monkeypatch.setattr(stream, "Vad", Loud)
    monkeypatch.setattr(stream, "LiveSentence", Live)
    sound = np.concatenate([np.full(16000, 16000), np.zeros(16000)]).astype("<i2").tobytes()

    def record(**start):
        orders = [{"type": "websocket.receive", "text": json.dumps({"type": "start", **start})}]
        orders += [{"type": "websocket.receive", "bytes": sound[i:i + 2560]} for i in range(0, len(sound), 2560)]
        orders += [{"type": "websocket.receive", "text": json.dumps({"type": "stop"})}]
        socket = Socket(orders)
        asyncio.run(stream.Stream(socket, Service()).run())
        return socket.sent

    sent = record(language="fa")
    assert not started and sent[0]["languages"] == ["de", "fa"]
    assert [e["type"] for e in sent] == ["ready", "live", "final", "stopped"]
    assert (sent[2]["text"], sent[2]["language"], sent[2]["live_text"]) == ("fa:", "fa", "")
    assert dataset.pending.get(sent[2]["id"])["language"] == "fa"
    sent = record()  # An older page names no language.
    assert len(started) == 1 and next(e for e in sent if e["type"] == "final")["text"] == "de:vorläufig"
    assert record(language="xx")[1]["code"] == "unknown_language"


def test_a_pass_is_signed_and_runs_out(monkeypatch):
    control = FakeRunPod()
    monkeypatch.setenv("ADMIN_KEY_SHA256", keys.fingerprint("geheim"))
    good = control.pass_for("person-1", 60)
    assert keys.check(good) == {"name": "person-1", "admin": False}
    assert keys.check(control.pass_for("person-1", -1)) is None
    assert keys.check(good[:-1] + ("0" if good[-1] != "0" else "1")) is None
    assert keys.check("mtp_x") is None and keys.check("mtp_x.y") is None
    control.env["ADMIN_KEY"] = "anders"
    assert keys.check(control.pass_for("person-1", 60)) is None


class Line:
    """A connection whose messages the test puts in; sent holds what came back."""
    def __init__(self, key):
        self.key, self.incoming, self.sent = key, asyncio.Queue(), []

    async def accept(self):
        pass

    async def close(self, code):
        pass

    async def receive_text(self):
        return json.dumps({"type": "auth", "key": self.key})

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, event):
        self.sent.append(event)

    def put(self, **order):
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(order)})

    def speak(self):
        sound = np.concatenate([np.full(16000, 16000), np.zeros(16000)]).astype("<i2").tobytes()
        for at in range(0, len(sound), 2560):
            self.incoming.put_nowait({"type": "websocket.receive", "bytes": sound[at:at + 2560]})

    def hang_up(self):
        self.incoming.put_nowait({"type": "websocket.disconnect"})

    def kinds(self):
        return [event["type"] for event in self.sent]

    async def until(self, kind, count=1):
        for _ in range(400):
            if self.kinds().count(kind) >= count:
                return [event for event in self.sent if event["type"] == kind][count - 1]
            await asyncio.sleep(0.005)
        raise AssertionError((kind, self.sent))


def test_the_phone_records_for_the_box_the_computer_names(monkeypatch):
    class Service:
        ready, training = True, False

        class accurate:
            @staticmethod
            def transcribe(audio, live_text, language):
                return f"Text {language}", [], "base"

        def touch(self):
            pass

    monkeypatch.setenv("ADMIN_KEY_SHA256", keys.fingerprint("geheim"))
    monkeypatch.setattr(stream, "Vad", Loud)
    control = FakeRunPod()

    async def scene():
        def connect(name):
            line = Line(control.pass_for(name, 60))
            return line, asyncio.create_task(stream.Stream(line, Service()).run())

        computer, at_computer = connect("person-1")
        phone, at_phone = connect("person-1")
        stranger, at_stranger = connect("person-2")
        assert (await phone.until("ready"))["target"] is None
        phone.put(type="start", target=True)
        assert (await phone.until("error"))["code"] == "no_target"
        computer.put(type="target", id="t1", language="fa", label="Anamnese")
        assert (await phone.until("target"))["target"] == {"id": "t1", "language": "fa", "label": "Anamnese"}
        # The phone goes dark with its last word: the computer still gets the text.
        phone.put(type="start", target=True)
        phone.speak()
        phone.hang_up()
        final = await computer.until("final")
        assert (final["text"], final["target"]) == ("Text fa", "t1")
        await computer.until("recording", 2)
        assert [e["on"] for e in computer.sent if e["type"] == "recording"] == [True, False]
        await at_phone
        # A computer whose line broke names its target again and gets what it may have missed.
        computer.hang_up()
        await at_computer
        computer, at_computer = connect("person-1")
        computer.put(type="target", id="t1", language="fa", label="Anamnese")
        assert (await computer.until("final"))["id"] == final["id"]
        # Another box takes over; when the computer goes, the phone is told.
        phone, at_phone = connect("person-1")
        assert (await phone.until("ready"))["target"]["id"] == "t1"
        computer.put(type="target", id="t2", language="de", label="Befund")
        assert (await phone.until("target"))["target"]["id"] == "t2"
        computer.hang_up()
        await at_computer
        assert (await phone.until("target", 2))["target"] is None
        phone.put(type="target", id="t3", language="xx", label="")
        assert (await phone.until("error"))["code"] == "invalid_target"
        assert stranger.kinds() == ["ready"]
        for line, task in ((phone, at_phone), (stranger, at_stranger)):
            line.hang_up()
            await task

    asyncio.run(asyncio.wait_for(scene(), 20))


class Loud:
    """Takes a window as speech when it is loud."""
    def reset(self):
        pass

    def __call__(self, window):
        return float(np.abs(window).max() > 0.1)


def run(segmenter, pattern):
    """pattern: (loud, seconds) pairs, given in odd pieces."""
    sound = np.concatenate([np.full(int(16000 * s), 0.5 if loud else 0, dtype=np.float32) for loud, s in pattern])
    events = []
    for start in range(0, len(sound), 777):
        events += segmenter.feed(sound[start:start + 777])
    return events + segmenter.flush()


def test_pauses_cut_sentences():
    events = run(Segmenter(Loud(), 700), [(0, 1), (1, 2), (0, .4), (1, 1), (0, 1), (1, 1)])
    assert [k for k, _ in events if k != "audio"] == ["open", "close", "open", "close"]
    first = next(v for k, v in events if k == "close")
    assert 3.9 < len(first) / 16000 < 4.6
    # What the live model gets is exactly what the accurate one gets.
    sent = np.concatenate([v for k, v in events if k == "audio"])
    assert len(sent) == sum(len(v) for k, v in events if k == "close")


def test_a_click_is_no_sentence_and_endless_speech_is_cut():
    assert [k for k, _ in run(Segmenter(Loud(), 700), [(0, 1), (1, .05), (0, 1)]) if k != "audio"] == ["open", "drop"]
    closes = [v for k, v in run(Segmenter(Loud(), 700), [(1, 60)]) if k == "close"]
    assert len(closes) == 3 and max(map(len, closes)) <= 27 * 16000 + WINDOW


def test_idle(monkeypatch):
    stops = []
    monkeypatch.setattr(power, "stop_pod", lambda: stops.append(1))
    monkeypatch.setenv("RUNPOD_POD_ID", "p")
    idle = power.Idle()
    idle.check(False)
    idle.last -= 31 * 60
    idle.check(True)  # Training: counts as use, and afterwards the whole time starts again.
    idle.check(False)
    assert not stops
    idle.last -= 31 * 60
    idle.check(False)
    assert stops == [1]


# ---------- control/podctl.py against a RunPod that only exists here ----------


A, B = "NVIDIA RTX A6000", "NVIDIA A40"


class FakeRunPod(podctl.Control):
    def __init__(self, pods=(), free=(), start_fails=False):
        super().__init__({"RUNPOD_API_KEY": "k", "NETWORK_VOLUME_ID": "v", "DATA_CENTER": "EU-RO-1", "IMAGE": "i",
                          "ADMIN_KEY": "geheim"})
        self.world, self.free, self.start_fails, self.calls = list(pods), free, start_fails, []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if (method, path) == ("GET", "/pods"):
            return {"pods": self.world}
        if (method, path) == ("GET", "/network-volumes"):
            return {"networkVolumes": [{"id": "v", "name": "my_volume", "dataCenter": "EU-RO-1"}]}
        if (method, path) == ("POST", "/pods"):
            if body["gpu"]["id"] not in self.free:
                raise podctl.ApiProblem(400, "no capacity")
            self.world.append(pod("new", "RUNNING"))
            return self.world[-1]
        found = next(p for p in self.world if p["id"] == path.split("/")[2])
        if method == "PATCH":
            found.update(body)
            return found
        if body and body["action"] == "start":
            if self.start_fails:
                raise podctl.ApiProblem(400, "not enough free GPUs on the host")
            found["status"] = "RUNNING"
        if body and body["action"] == "stop":
            found["status"] = "EXITED"
        return found

    def health(self, found):
        return {"ready": True, "training": False, "models": {}} if found["status"] == "RUNNING" else None


def pod(key, status, name="mt-speech", image="i", gpu="NVIDIA RTX A6000"):
    return {"id": key, "name": name, "status": status, "createdAt": "2026-12-17T10:00:00Z",
            "startedAt": "2026-12-17T10:00:00Z", "cost": 0.5, "gpu": {"id": gpu}, "image": image}


def test_start_takes_the_stopped_pod_and_sets_the_brake():
    control = FakeRunPod([pod("old", "EXITED"), pod("foreign", "RUNNING", "other")])
    assert control.start(step=0) == "https://old-8000.proxy.runpod.net"
    _, _, body = next(c for c in control.calls if c[1] == "/pods/old/action")
    assert body["action"] == "start" and body["stopAt"].endswith("Z")


def test_a_stopped_pod_gets_todays_settings_before_it_starts():
    control = FakeRunPod([{**pod("old", "EXITED"), "env": {"ADMIN_KEY_SHA256": "older", "OWN": "1"}}])
    control.env["SITE_ORIGIN"] = "https://site.example"
    control.start(step=0)
    env = control.world[0]["env"]
    assert env["OWN"] == "1" and env["ADMIN_KEY_SHA256"] == keys.fingerprint("geheim")
    assert env["ALLOWED_ORIGINS"].endswith(",https://site.example")
    assert [c[0] for c in control.calls if c[0] in ("PATCH", "POST")] == ["PATCH", "POST"]
    control.stop()
    control.calls.clear()
    control.start(step=0)
    assert "PATCH" not in [c[0] for c in control.calls]


def test_start_makes_a_new_pod_when_the_gpu_is_taken():
    control = FakeRunPod([pod("old", "EXITED")], free=[B], start_fails=True)
    assert "new" in control.start(step=0)
    body = [c[2] for c in control.calls if c[:2] == ("POST", "/pods")][-1]
    assert body["gpu"]["id"] == B and body["mounts"]["network"][0] == {"volumeId": "v", "path": "/workspace"}
    assert "geheim" not in json.dumps(body)
    assert all(c[0] != "DELETE" for c in control.calls)


def test_a_stopped_pod_gets_the_new_image():
    control = FakeRunPod([pod("old", "EXITED", image="older")], free=[A])
    assert "old" in control.start(step=0)
    assert control.world[0]["image"] == "i" and len(control.world) == 1


def test_start_never_makes_a_second_pod():
    control = FakeRunPod([pod("on", "RUNNING")], free=[A])
    control.start(step=0)
    assert all(method == "GET" for method, *_ in control.calls)


def test_only_gpus_with_enough_memory():
    control = FakeRunPod([pod("small", "EXITED", gpu="NVIDIA L4")], free=["NVIDIA L4", B])
    assert "new" in control.start(step=0)
    tried = [c[2]["gpu"]["id"] for c in control.calls if c[:2] == ("POST", "/pods")]
    assert tried == [A, B] and control.world[0]["status"] == "EXITED"
    assert all(podctl.GPUS[name] >= 32 for name in control.gpus())
    control.env["MIN_GPU_GB"] = "48"
    assert "NVIDIA GeForce RTX 5090" not in control.gpus() and B in control.gpus()


def test_the_volume_may_be_given_by_name():
    control = FakeRunPod(free=[A])
    control.env["NETWORK_VOLUME_ID"] = "my_volume"
    control.create()
    assert control.calls[-1][2]["mounts"]["network"][0]["volumeId"] == "v"
    control.env["NETWORK_VOLUME_ID"] = "other"
    with pytest.raises(podctl.Problem, match="my_volume"):
        control.create()


def test_no_gpu_is_said():
    with pytest.raises(podctl.Problem, match="Keine der GPUs"):
        FakeRunPod().start(step=0)


def test_stop_is_never_terminate_and_leaves_other_pods():
    control = FakeRunPod([pod("on", "RUNNING"), pod("foreign", "RUNNING", "other")])
    assert control.stop() == 1
    assert [c[2] for c in control.calls if c[0] == "POST"] == [{"action": "stop"}]
    assert control.status()["state"] == "off"


def test_the_panel_gives_the_key_only_to_its_own_page():
    podctl.Panel.control = FakeRunPod([pod("on", "RUNNING")])
    server = podctl.http.server.ThreadingHTTPServer(("127.0.0.1", 0), podctl.Panel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/control/status"
    assert podctl.get_json(url, headers={"X-Panel": "1"})["key"] == "geheim"
    for headers in ({}, {"X-Panel": "1", "Host": "evil.example"}):
        with pytest.raises(urllib.error.HTTPError):
            podctl.get_json(url, headers=headers)
    server.shutdown()


def test_the_create_body_fits_runpods_schema():
    """Field names of CreatePodRequest, https://api.runpod.io/v2/openapi.json, read on 2026-12-17."""
    control = FakeRunPod(free=[A])
    control.create()
    body = control.calls[-1][2]
    assert set(body) <= {"name", "image", "cloud", "dataCenterIds", "gpu", "disk", "ports", "stopAt", "mounts", "env",
                         "registry"}
    assert set(body["gpu"]) == {"id", "count", "minCudaVersion"}
    assert io.StringIO(json.dumps(body)).read()
