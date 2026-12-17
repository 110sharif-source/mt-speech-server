"""Where things live on the volume, and small JSON files written so that a stop in the middle never leaves half a file.

/workspace/models/   base/ (downloaded once), whisper/<version>/ (fine-tuned, each with eval.json), training/<job>/
/workspace/data/     audio/<id>.wav (16 kHz mono) and metadata.jsonl
/workspace/config/   glossary.json, replacements.json (for Persian glossary-fa.json, replacements-fa.json),
                     api_keys.json, active_model.json, settings.json
/workspace/hf/       the Hugging Face cache
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", "/workspace"))
MODELS, DATA, CONFIG, HF = ROOT / "models", ROOT / "data", ROOT / "config", ROOT / "hf"
VERSIONS, BASE, JOBS, AUDIO = MODELS / "whisper", MODELS / "base", MODELS / "training", DATA / "audio"
METADATA = DATA / "metadata.jsonl"
LOCK = threading.RLock()

# What can be spoken. The live model knows no Persian, so nothing is sent to it then and only the accurate text comes.
LANGUAGES = {"de": {"live": True}, "fa": {"live": False}}

DEFAULT_SETTINGS = {
    "language": "de",  # For a recording that names none, and the language the training is for.
    "idle_minutes": 30,
    "initial_prompt": "Ärztlicher Befund in deutscher medizinischer Fachsprache.",
    "initial_prompt_fa": "این متن یک گزارش پزشکی به زبان فارسی است.",
    "pause_ms": 700,
}


def prepare():
    for folder in (VERSIONS, BASE, JOBS, AUDIO, CONFIG, HF):
        folder.mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def read_json(path, default):
    """The file's value, or default when there is no file. A damaged file raises: it must not be silently replaced."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def settings():
    return {**DEFAULT_SETTINGS, **read_json(CONFIG / "settings.json", {})}


def update_settings(changes):
    checks = {
        "language": lambda v: isinstance(v, str) and v in LANGUAGES,
        "idle_minutes": lambda v: type(v) is int and 2 <= v <= 1440,
        "initial_prompt": lambda v: isinstance(v, str) and len(v) <= 500,
        "initial_prompt_fa": lambda v: isinstance(v, str) and len(v) <= 500,
        "pause_ms": lambda v: type(v) is int and 300 <= v <= 3000,
    }
    for name, value in changes.items():
        if name not in checks or not checks[name](value):
            raise ValueError(f"invalid setting: {name}")
    with LOCK:
        merged = {**settings(), **changes}
        write_json(CONFIG / "settings.json", merged)
    return merged
