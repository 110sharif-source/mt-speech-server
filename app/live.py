"""The live model: Voxtral Mini 4B Realtime in vLLM, a process of its own on an inner port, and one sentence on it.

vLLM's realtime protocol (v0.35): session.created -> session.update {model} -> input_audio_buffer.commit (starts) ->
input_audio_buffer.append {base64 PCM16 16 kHz} ... -> commit {final: true}; back come transcription.delta and
transcription.done. Every sentence has a connection of its own, so no text can get into its neighbour's.
"""
import asyncio
import base64
import json
import logging
import os
import signal
import subprocess
import time
import urllib.request

import numpy as np
import websockets

from . import store

logger = logging.getLogger(__name__)
REPO = os.environ.get("LIVE_REPO", "mistralai/Voxtral-Mini-4B-Realtime-2602")
FOLDER = store.BASE / "voxtral-realtime"
PORT = int(os.environ.get("LIVE_PORT", "8001"))
EXTERNAL = os.environ.get("LIVE_EXTERNAL", "")  # host:port of a server that already runs (tests).
ADDRESS = EXTERNAL or f"127.0.0.1:{PORT}"
NAME = "live"


def command():
    return [
        os.environ.get("VLLM_BIN", "vllm"), "serve", str(FOLDER), "--served-model-name", NAME,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
        # One token is 80 ms of sound: 2048 are over 2 minutes, a sentence here is at most 27 seconds. The memory
        # vLLM insists on grows with it: 4096 need 4.6 GiB, more than is left on a 24 GB card such as the L4.
        "--max-model-len", os.environ.get("LIVE_MAX_LEN", "2048"), "--max-num-seqs", "8",
        "--gpu-memory-utilization", os.environ.get("LIVE_GPU_SHARE", "0.62"),
        # No compiling at the start: it would cost more than the three minutes a start may take.
        "--enforce-eager", *os.environ.get("LIVE_EXTRA_ARGS", "").split()]


class LiveServer:
    def __init__(self):
        self.process = None

    def start(self):
        if EXTERNAL or self.alive():
            return
        env = {**os.environ, "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1"}
        env["LD_LIBRARY_PATH"] = os.environ.get("VLLM_LD_LIBRARY_PATH", env.get("LD_LIBRARY_PATH", ""))
        for secret in ("ADMIN_KEY_SHA256", "RUNPOD_API_KEY", "STOP_API_KEY"):
            env.pop(secret, None)
        self.process = subprocess.Popen(command(), env=env, start_new_session=True)

    def alive(self):
        return bool(EXTERNAL) or (self.process is not None and self.process.poll() is None)

    def healthy(self):
        try:
            with urllib.request.urlopen(f"http://{ADDRESS}/health", timeout=2) as answer:
                return answer.status == 200
        except OSError:
            return False

    def wait_ready(self, seconds=900):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self.alive():
                raise RuntimeError("vLLM stopped while starting; see the pod's log")
            if self.healthy():
                return
            time.sleep(1)
        raise RuntimeError("vLLM was not ready in time")

    def stop(self):
        if EXTERNAL or self.process is None:
            return
        if self.process.poll() is None:
            # The whole group: vLLM's engine is a child process and holds the GPU memory.
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(30)
        self.process = None


class LiveSentence:
    """Sound in with add(), text out through on_text(whole text so far). Failing here never stops the recording: the
    accurate text does not depend on it."""

    def __init__(self, on_text):
        self.on_text, self.text = on_text, ""
        self.queue = asyncio.Queue()
        self.task = asyncio.create_task(self._run())

    def add(self, samples):
        self.queue.put_nowait(samples)

    async def finish(self, timeout=6):
        """The live text of the whole sentence, or as much of it as there is after the time-out."""
        self.queue.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.shield(self.task), timeout)
        except asyncio.TimeoutError:
            logger.warning("live text did not finish in time")
            self.cancel()
        return self.text.strip()

    def cancel(self):
        self.task.cancel()

    async def _run(self):
        try:
            async with websockets.connect(f"ws://{ADDRESS}/v1/realtime", max_size=None, open_timeout=5) as socket:
                await socket.send(json.dumps({"type": "session.update", "model": NAME}))
                await socket.send(json.dumps({"type": "input_audio_buffer.commit"}))
                sender = asyncio.create_task(self._send(socket))
                try:
                    async for message in socket:
                        event = json.loads(message)
                        if event["type"] == "transcription.delta" and event["delta"]:
                            self.text += event["delta"]
                            await self.on_text(self.text.strip())
                        elif event["type"] == "transcription.done":
                            return
                        elif event["type"] == "error":
                            logger.error("vLLM refused: %s", event.get("code"))
                            return
                finally:
                    sender.cancel()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error("live connection failed: %s", type(error).__name__)

    async def _send(self, socket):
        while True:
            samples = await self.queue.get()
            if samples is None:
                await socket.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
                return
            pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
            await socket.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(pcm).decode()}))


async def warm_up():
    """The first sentence is slow; let it be one of silence."""
    async def ignore(_):
        pass
    sentence = LiveSentence(ignore)
    sentence.add(np.zeros(16000, dtype=np.float32))
    await sentence.finish(60)
