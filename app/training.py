"""One training at a time: make room on the GPU, train, examine the old and the new model on the same test sentences,
activate the new one only if it is better, and put everything back to work."""
import json
import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone

from . import accurate, dataset, models, store

logger = logging.getLogger(__name__)
MIN_TRAIN, MIN_TEST = int(os.environ.get("MIN_TRAIN", "20")), int(os.environ.get("MIN_TEST", "5"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENDED = ("activated", "kept_old", "failed", "cancelled", "interrupted")


class Refused(Exception):
    """The training cannot start; the text says why."""


class Training:
    def __init__(self, service):
        self.service, self.job, self.process, self.cancelled = service, None, None, False
        self.lock = threading.Lock()
        for path in sorted(store.JOBS.glob("*/job.json")):
            self.job = store.read_json(path, None)
            if self.job and self.job["state"] not in ENDED:
                self._update(state="interrupted", ended=store.now())  # The pod went off in the middle.

    @property
    def running(self):
        return self.job is not None and self.job["state"] not in ENDED

    def _update(self, **values):
        self.job = {**self.job, **values}
        store.write_json(store.JOBS / self.job["id"] / "job.json", self.job)

    def start(self, epochs=4, rate=1e-4):
        if type(epochs) is not int or not 1 <= epochs <= 20 or not isinstance(rate, float) or not 1e-6 <= rate <= 1e-3:
            raise Refused("epochs: 1 to 20, learning_rate: 0.000001 to 0.001")
        with self.lock:
            if self.running:
                raise Refused("a training is already running")
            if not self.service.ready:
                raise Refused("the models are not loaded yet")
            train, test = dataset.training_sets(dataset.rows(), store.settings()["language"])
            if len(train) < MIN_TRAIN or len(test) < MIN_TEST:
                raise Refused(f"not enough data: {len(train)} of {MIN_TRAIN} training and {len(test)} of {MIN_TEST} "
                              "test sentences")
            name = datetime.now(timezone.utc).strftime("ft-%Y%m%d-%H%M%S")
            (store.JOBS / name).mkdir(parents=True)
            self.cancelled = False
            self.job = {"id": name}
            self._update(state="preparing", started=store.now(), epochs=epochs, learning_rate=rate,
                         train_sentences=len(train), test_sentences=len(test), previous=accurate.active_version())
        threading.Thread(target=self._run, args=(epochs, rate), daemon=True).start()
        return self.job

    def cancel(self):
        if not self.running:
            return False
        self.cancelled = True
        process = self.process
        if process and process.poll() is None:
            process.terminate()
        return True

    def _child(self, python, arguments, marker, on_line=None):
        """Runs a step; its output goes to log.txt, the last line that starts with marker comes back."""
        if self.cancelled:
            raise InterruptedError
        env = {k: v for k, v in os.environ.items() if k not in ("RUNPOD_API_KEY", "STOP_API_KEY")}
        if python != sys.executable:
            env["LD_LIBRARY_PATH"] = os.environ.get("VLLM_LD_LIBRARY_PATH", env.get("LD_LIBRARY_PATH", ""))
        found = None
        with open(store.JOBS / self.job["id"] / "log.txt", "a", encoding="utf-8") as log:
            self.process = subprocess.Popen([python, "-m", *arguments], cwd=ROOT, env=env, text=True,
                                            encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in self.process.stdout:
                log.write(line)
                log.flush()
                if line.startswith(marker + " "):
                    found = json.loads(line[len(marker) + 1:])
                    if on_line:
                        on_line(found)
            code = self.process.wait()
        if self.cancelled:
            raise InterruptedError
        if code or found is None:
            raise RuntimeError(f"{arguments[0]} ended with code {code}; see log.txt")
        return found

    def _run(self, epochs, rate):
        new = store.VERSIONS / self.job["id"]
        state = {"state": "failed"}
        try:
            self.service.pause()
            models.fetch_trainable()
            self._update(state="training")
            self._child(os.environ.get("TRAIN_PYTHON", sys.executable),
                        ["app.train_whisper", "--base", str(models.TRAINABLE), "--out", str(new), "--epochs",
                         str(epochs), "--rate", str(rate), "--language", store.settings()["language"],
                         "--batch", os.environ.get("TRAIN_BATCH", "8"),
                         "--quantization", os.environ.get("TRAIN_QUANTIZATION", "float16")],
                        "PROGRESS", lambda p: self._update(progress=p))
            self._update(state="evaluating")
            previous = self.job["previous"]
            before = self._child(sys.executable, ["app.evaluate", str(accurate.version_dir(previous))], "RESULT")
            after = self._child(sys.executable, ["app.evaluate", str(new)], "RESULT")
            better = after["wer"] < before["wer"] or (after["wer"] == before["wer"] and after["cer"] < before["cer"])
            store.write_json(new / "eval.json", {
                "created": store.now(), "new": after, "compared_with": {"version": previous, **before},
                "better": better, "epochs": epochs, "learning_rate": rate,
                "train_sentences": self.job["train_sentences"], "base": models.TRAINABLE_REPO})
            if better:
                accurate.set_active(new.name)
            state = {"state": "activated" if better else "kept_old", "before": before, "after": after}
        except InterruptedError:
            state = {"state": "cancelled"}
        except Exception as error:
            logger.exception("training failed")
            state = {"state": "failed", "error": str(error)[:300]}
        finally:
            self.process = None
            self.service.resume()
            self._update(**state, ended=store.now())

