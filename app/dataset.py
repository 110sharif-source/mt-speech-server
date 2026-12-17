"""Training data: the sound of a sentence with its corrected text.

A finished sentence waits in memory only. It is written to the volume when its correction is saved, never before.
About 15 % go to the set "test", for ever: the set is chosen once, when a sentence is first saved, and a text that is
already known stays in the set it has, so that the same sentence is never both learned and examined.
"""
import json
import re
import time
import wave
from collections import OrderedDict

import numpy as np

from . import store

TEST_SHARE = 0.15
KEEP_SECONDS, KEEP_COUNT = 12 * 3600, 400
RATE = 16000
ID = re.compile(r"[0-9a-f]{32}")


class Pending:
    def __init__(self):
        self.rows = OrderedDict()

    def put(self, key, row):
        with store.LOCK:
            self.rows[key] = {**row, "at": time.monotonic()}
            while self.rows and (len(self.rows) > KEEP_COUNT
                                 or time.monotonic() - next(iter(self.rows.values()))["at"] > KEEP_SECONDS):
                self.rows.popitem(last=False)

    def get(self, key):
        return self.rows.get(key)


pending = Pending()


def normal(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def rows():
    try:
        with open(store.METADATA, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except FileNotFoundError:
        return []


def _write(all_rows):
    store.write_text(store.METADATA, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows))


def language_of(row):
    return row.get("language", "de")  # Rows from before there were two languages have none.


def choose_set(existing, text):
    for row in existing:
        if normal(row["corrected_text"]) == normal(text):
            return row["set"]
    tests = sum(row["set"] == "test" for row in existing)
    # The 4th sentence is the first test one, then every time the share falls behind.
    return "test" if tests + 0.5 < TEST_SHARE * (len(existing) + 1) else "train"


def save_correction(key, text, user, admin=False):
    """Returns the saved row; KeyError when the sentence is unknown, no longer kept or somebody else's."""
    if not ID.fullmatch(key):
        raise KeyError(key)
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError("corrected text must have 1 to 2000 characters")
    text = " ".join(text.split())
    with store.LOCK:
        existing = rows()
        for row in existing:
            if row["id"] == key:
                if row["user"] != user and not admin:
                    raise KeyError(key)
                row.update(corrected_text=text, corrected_at=store.now())
                _write(existing)
                return row
        waiting = pending.get(key)
        if waiting is None or (waiting["user"] != user and not admin):
            raise KeyError(key)
        row = {"id": key, "audio": f"audio/{key}.wav", "seconds": round(len(waiting["audio"]) / RATE, 2),
               "model_text": waiting["text"], "live_text": waiting["live_text"], "corrected_text": text,
               "user": waiting["user"], "model": waiting["model"], "date": store.now(),
               "language": waiting["language"],
               "set": choose_set([r for r in existing if language_of(r) == waiting["language"]], text)}
        write_wav(store.AUDIO / f"{key}.wav", waiting["audio"])
        _write([*existing, row])
        return row


def delete(key):
    with store.LOCK:
        existing = rows()
        kept = [row for row in existing if row["id"] != key]
        if len(kept) == len(existing):
            return False
        _write(kept)
        (store.AUDIO / f"{key}.wav").unlink(missing_ok=True)
    return True


def training_sets(all_rows, language):
    """(train, test) of one language: the others' sentences would only blur it."""
    all_rows = [row for row in all_rows if language_of(row) == language]
    tests = [row for row in all_rows if row["set"] == "test"]
    examined = {normal(row["corrected_text"]) for row in tests}
    return [r for r in all_rows if r["set"] == "train" and normal(r["corrected_text"]) not in examined], tests


def write_wav(path, audio):
    samples = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(samples.tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected 16 kHz mono 16 bit")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
