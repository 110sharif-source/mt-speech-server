"""Switches the pod off when nobody needs it. The pod is stopped, never terminated."""
import json
import logging
import os
import time
import urllib.error
import urllib.request

from . import store

logger = logging.getLogger(__name__)
API = os.environ.get("RUNPOD_API", "https://api.runpod.io/v2")


class Idle:
    def __init__(self):
        self.last = time.monotonic()
        self.problem = None

    def touch(self):
        self.last = time.monotonic()

    def left(self):
        """Seconds until the pod is stopped."""
        return max(0, round(store.settings()["idle_minutes"] * 60 - (time.monotonic() - self.last)))

    def check(self, busy):
        """Called every few seconds. Training counts as use; when it ends the full time starts again."""
        if busy:
            self.touch()
        elif self.left() == 0 and os.environ.get("RUNPOD_POD_ID"):
            self.problem = stop_pod()
            if self.problem:
                logger.error("the pod could not stop itself: %s", self.problem)


def stop_pod():
    """None when RunPod took the order, otherwise what went wrong. RunPod gives every pod a key of its own; should it
    not be allowed to stop the pod, STOP_API_KEY (a RunPod secret) is tried."""
    problem = "no RunPod key in the pod"
    for name in ("RUNPOD_API_KEY", "STOP_API_KEY"):
        key = os.environ.get(name)
        if not key:
            continue
        request = urllib.request.Request(
            f"{API}/pods/{os.environ['RUNPOD_POD_ID']}/action", method="POST",
            data=json.dumps({"action": "stop"}).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "User-Agent": "speech-server"})
        try:
            with urllib.request.urlopen(request, timeout=30):
                return None
        except urllib.error.HTTPError as error:
            problem = f"{name}: HTTP {error.code}"
        except OSError as error:
            problem = f"{name}: {type(error).__name__}"
    return problem
