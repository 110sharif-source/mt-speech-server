"""The accurate model: Whisper large-v3 on faster-whisper, with the glossary as hotwords."""
import logging
import os
import threading
from pathlib import Path

from . import glossary, store

logger = logging.getLogger(__name__)
ACTIVE = store.CONFIG / "active_model.json"
BASE_REPO = os.environ.get("WHISPER_REPO", "Systran/faster-whisper-large-v3")
BASE_DIR = store.BASE / "whisper-ct2"
DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
COMPUTE = os.environ.get("WHISPER_COMPUTE", "float16")


def active_version():
    return store.read_json(ACTIVE, {}).get("version", "base")


def version_dir(version):
    """The folder of "base" or of a fine-tuned version; KeyError for anything else."""
    if version == "base":
        return BASE_DIR
    if version not in {p.name for p in store.VERSIONS.iterdir() if (p / "model.bin").is_file()}:
        raise KeyError(version)
    return store.VERSIONS / version


def set_active(version):
    version_dir(version)
    store.write_json(ACTIVE, {"version": version, "since": store.now()})


def versions():
    active = active_version()
    found = [{"version": "base", "active": active == "base", "evaluation": None}]
    for folder in sorted(store.VERSIONS.iterdir()):
        if (folder / "model.bin").is_file():
            found.append({"version": folder.name, "active": folder.name == active,
                          "evaluation": store.read_json(folder / "eval.json", None)})
    return found


PERSIAN = str.maketrans("يىك", "ییک")  # Whisper now and then writes the Arabic forms of these letters.


def decode(model, audio, live_text, settings):
    """One sentence, in settings["language"]. Also used by evaluate.py, so that a model is examined just as it is
    used."""
    language = settings["language"]

    def count(text):
        return len(model.hf_tokenizer.encode(text, add_special_tokens=False).ids)

    def listen(hotwords):
        segments, _ = model.transcribe(
            audio, language=language, task="transcribe", beam_size=5, without_timestamps=True,
            condition_on_previous_text=False, vad_filter=False, initial_prompt=opening or None,
            hotwords=", ".join(hotwords) or None)
        text = " ".join(" ".join(segment.text for segment in segments).split())
        return text.translate(PERSIAN) if language == "fa" else text

    opening = settings["initial_prompt" if language == "de" else f"initial_prompt_{language}"].strip()
    while opening and count(" " + opening) > glossary.PROMPT_TOKENS:
        opening = opening.rpartition(" ")[0]
    hotwords = glossary.select(live_text, count, language=language)
    if not live_text and len(hotwords) < len(glossary.terms(language)):
        # Not all terms fit and no live text says which ones were heard: a first hearing without any says it.
        hotwords = glossary.select(listen([]), count, language=language)
    return glossary.apply_replacements(listen(hotwords), language), hotwords


def load(folder):
    from faster_whisper import WhisperModel
    return WhisperModel(str(folder), device=DEVICE, compute_type=COMPUTE)


class Accurate:
    def __init__(self):
        self.model, self.version = None, None
        self.lock = threading.Lock()

    def start(self):
        version = active_version()
        try:
            folder = version_dir(version)
        except KeyError:
            logger.error("active version %s is missing; using base", version)
            version, folder = "base", BASE_DIR
        with self.lock:
            self.model = None
            self.model, self.version = load(Path(folder)), version

    def stop(self):
        with self.lock:
            if self.model is not None:
                self.model.model.unload_model()  # Gives the GPU memory back now, not some time later.
            self.model = None

    def transcribe(self, audio, live_text, language):
        with self.lock:
            if self.model is None:
                raise RuntimeError("accurate model not loaded")
            text, hotwords = decode(self.model, audio, live_text,
                                    {**store.settings(), "language": language})
            return text, hotwords, self.version
