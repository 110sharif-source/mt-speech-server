"""Downloads, each once: onto the volume, with a mark when it is complete."""
import logging
import os

from . import accurate, live, store

logger = logging.getLogger(__name__)
TRAINABLE_REPO = os.environ.get("TRAIN_REPO", "openai/whisper-large-v3")
TRAINABLE = store.BASE / "whisper-hf"


def fetch(repo, folder, patterns):
    mark = folder / ".complete"
    if mark.is_file() and mark.read_text(encoding="utf-8") == repo:
        return
    from huggingface_hub import snapshot_download
    logger.info("downloading %s", repo)
    snapshot_download(repo, local_dir=str(folder), allow_patterns=patterns)
    store.write_text(mark, repo)


def fetch_accurate():
    fetch(accurate.BASE_REPO, accurate.BASE_DIR, ["*.json", "model.bin", "vocabulary.*"])


def fetch_live():
    if not live.EXTERNAL:
        # The repository holds the weights twice; vLLM reads Mistral's own format.
        fetch(live.REPO, live.FOLDER, ["params.json", "tekken.json", "consolidated.safetensors"])


def fetch_trainable():
    fetch(TRAINABLE_REPO, TRAINABLE, ["*.json", "*.txt", "model.safetensors"])
