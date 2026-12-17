"""Switches the RunPod pod of the speech server on and off, from the owner's computer. Standard library only.

    python control/podctl.py init      makes control/.env (then fill in its first lines)
    python control/podctl.py start     on: waits until both models are loaded and prints the API address
    python control/podctl.py stop      off (Stop, never Terminate; the data stay on the network volume)
    python control/podctl.py status    on/off, address, running time, estimated cost
    python control/podctl.py panel     the test page with the power buttons, http://127.0.0.1:4290/
    python control/podctl.py train | train-status | train-cancel

There is never more than one pod on: start uses a running one, then the stopped ones, newest first, and only when no
stopped one gets its GPU back it makes a new one from the same image and the same network volume.
"""
import base64
import hashlib
import hmac
import http.server
import json
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "static"
ENV = HERE / ".env"
PORT = 4290
ON = ("PROVISIONING", "STARTING", "RUNNING")
# RunPod's GPU names and their memory in GB (docs.runpod.io/references/gpu-types), in the order they are tried:
# cheap ones first, prices per hour as of 2026-12-17.
GPUS = {
    "NVIDIA RTX A6000": 48,  # 0.69 $
    "NVIDIA A40": 48,  # 0.59 $, a little slower
    "NVIDIA L40": 48,  # 0.82 $
    "NVIDIA L40S": 48,  # 1.09 $
    "NVIDIA RTX 6000 Ada Generation": 48,  # 1.09 $
    "NVIDIA RTX 5000 Ada Generation": 32,
    "NVIDIA RTX PRO 4500 Blackwell": 32,  # 1.15 $
    "NVIDIA GeForce RTX 5090": 32,  # 1.39 $
    "NVIDIA GeForce RTX 4090": 24,
    "NVIDIA RTX A5000": 24,
    "NVIDIA L4": 24,
}
TEMPLATE = """# Private. Never send this file to anyone and never put it into a chat or a repository.

# RunPod > Settings > API Keys
RUNPOD_API_KEY=
# RunPod > Storage: the ID (or the name) of the network volume, and its data center, e.g. EU-RO-1
NETWORK_VOLUME_ID=
DATA_CENTER=
# The image built by GitHub Actions: the line "IMAGE=..." in the summary of the run
IMAGE=
# Only for a private image: the ID of the registry credential at RunPod
REGISTRY_ID=
# Only if the pod cannot stop itself: the NAME of a RunPod secret that holds a key allowed to stop pods
STOP_SECRET=

# Smallest GPU memory in GB; podctl.py holds the list of the GPUs and their order.
MIN_GPU_GB=32
MIN_CUDA=13.0
# The website whose page may talk to the pod besides this computer's panel, e.g. https://example.org
SITE_ORIGIN=
# Emergency brake: RunPod itself stops the pod after so many hours, whatever happens.
MAX_HOURS=8
POD_NAME=mt-speech
# Made by init; the pod only gets its fingerprint.
ADMIN_KEY={key}
"""


class Problem(Exception):
    pass


class ApiProblem(Problem):
    def __init__(self, status, detail):
        super().__init__(f"RunPod {status}: {detail}")
        self.status = status


def load_env(path=ENV):
    if not path.is_file():
        raise Problem("control/.env is missing; run: python control/podctl.py init")
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, equals, value = line.partition("=")
        if equals and not line.lstrip().startswith("#"):
            values[name.strip()] = value.strip().strip('"')
    missing = [n for n in ("RUNPOD_API_KEY", "NETWORK_VOLUME_ID", "DATA_CENTER", "IMAGE", "ADMIN_KEY")
               if not values.get(n)]
    if missing:
        raise Problem("control/.env still needs: " + ", ".join(missing))
    return values


def get_json(url, method="GET", body=None, headers=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={
        "User-Agent": "speech-server-control", "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        raw = answer.read()
        return json.loads(raw) if raw else {}


class Control:
    def __init__(self, env, api="https://api.runpod.io/v2", proxy="https://{id}-8000.proxy.runpod.net"):
        self.env, self.api, self.proxy = env, api, proxy
        self.name = env.get("POD_NAME") or "mt-speech"
        self.hours = float(env.get("MAX_HOURS") or 8)
        self.lock = threading.Lock()
        self.message, self.busy, self.cancelled = "", False, False

    def call(self, method, path, body=None):
        try:
            return get_json(self.api + path, method, body, {"Authorization": "Bearer " + self.env["RUNPOD_API_KEY"]})
        except urllib.error.HTTPError as error:
            try:
                answer = json.loads(error.read())
                detail = "; ".join([str(answer.get("detail", "")), *map(str, answer.get("errors") or [])])
            except ValueError:
                detail = error.reason
            raise ApiProblem(error.code, detail[:400]) from None
        except OSError as error:
            raise Problem(f"RunPod ist nicht erreichbar ({type(error).__name__}).") from None

    def pods(self):
        """Our pods, newest first."""
        found = [p for p in self.call("GET", "/pods").get("pods", [])
                 if p["name"] == self.name and p["status"] != "TERMINATED"]
        return sorted(found, key=lambda p: p.get("startedAt") or p["createdAt"], reverse=True)

    def gpus(self):
        """The GPUs a pod may have, in the order they are tried."""
        least = float(self.env.get("MIN_GPU_GB") or 32)
        found = [name for name, memory in GPUS.items() if memory >= least]
        if not found:
            raise Problem(f"Keine bekannte GPU hat {least:g} GB (MIN_GPU_GB in control/.env).")
        return found

    def brake(self):
        return (datetime.now(timezone.utc) + timedelta(hours=self.hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def url(self, pod):
        return self.proxy.format(id=pod["id"])

    def health(self, pod):
        """The server's own state; None as long as it does not answer."""
        try:
            return get_json(self.url(pod) + "/health", timeout=8)
        except (OSError, ValueError):
            return None

    def say(self, text):
        self.message = text
        print(time.strftime("%H:%M:%S"), text, flush=True)

    def boot(self):
        """A pod that is on, or on its way."""
        pods = self.pods()
        for pod in pods:
            if pod["status"] in ON:
                return pod
        for pod in pods:
            if (pod.get("gpu") or {}).get("id") not in self.gpus():
                continue  # Its GPU has too little memory.
            try:
                self.refresh(pod)
                self.say(f"Pod {pod['id']} wird gestartet.")
                return self.call("POST", f"/pods/{pod['id']}/action", {"action": "start", "stopAt": self.brake()})
            except ApiProblem as problem:
                if problem.status in (401, 402, 403):
                    raise  # Key or balance: a new pod would not help.
                self.say(f"Pod {pod['id']} startet nicht: {problem}")
        return self.create()

    def pod_env(self):
        """What the pod is told. Of the admin key only its fingerprint."""
        origins = [f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}", self.env.get("SITE_ORIGIN", "")]
        values = {"ADMIN_KEY_SHA256": hashlib.sha256(self.env["ADMIN_KEY"].encode()).hexdigest(),
                  "ALLOWED_ORIGINS": ",".join(o for o in origins if o)}
        if self.env.get("STOP_SECRET"):
            values["STOP_API_KEY"] = "{{ RUNPOD_SECRET_%s }}" % self.env["STOP_SECRET"]
        return values

    def pass_for(self, name, seconds):
        """What lets a browser speak to the pod as this person for a while, without any key (app/keys.py reads it)."""
        told = json.dumps({"name": name, "until": int(time.time() + seconds)}).encode()
        body = base64.urlsafe_b64encode(told).decode()
        secret = hashlib.sha256(self.env["ADMIN_KEY"].encode()).hexdigest()
        return f"mtp_{body}." + hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()

    def refresh(self, pod):
        """Gives a stopped pod today's image and settings. Its computer keeps the large parts of the image that did
        not change, so that is much quicker than a new pod."""
        now, changes = self.call("GET", f"/pods/{pod['id']}"), {}
        had = now.get("env") or {}
        if any(had.get(name) != value for name, value in self.pod_env().items()):
            changes["env"] = {**had, **self.pod_env()}
        if now.get("image") != self.env["IMAGE"]:
            changes["image"] = self.env["IMAGE"]
        if changes:
            self.call("PATCH", f"/pods/{pod['id']}", changes)

    def volume(self):
        """(ID, data center) of the network volume; .env may hold its ID or its name."""
        wanted = self.env["NETWORK_VOLUME_ID"]
        try:
            volumes = self.call("GET", "/network-volumes").get("networkVolumes", [])
        except ApiProblem as problem:
            if problem.status != 403:
                raise
            return wanted, self.env["DATA_CENTER"]  # The key may not read volumes: take .env at its word.
        found = [v for v in volumes if wanted in (v["id"], v["name"])]
        if len(found) != 1:
            known = ", ".join(f"{v['id']} ({v['name']}, {v['dataCenter']})" for v in volumes) or "keins"
            raise Problem(f"NETWORK_VOLUME_ID in control/.env passt zu keinem Volume. Vorhanden: {known}")
        return found[0]["id"], found[0]["dataCenter"]

    def create(self):
        env = self.env
        volume, center = self.volume()
        problem = None
        for gpu in self.gpus():
            body = {
                "name": self.name, "image": env["IMAGE"], "cloud": "SECURE", "dataCenterIds": [center],
                "gpu": {"id": gpu, "count": 1, "minCudaVersion": env.get("MIN_CUDA") or "13.0"},
                "disk": 30, "ports": ["8000/http"], "stopAt": self.brake(),
                "mounts": {"network": [{"volumeId": volume, "path": "/workspace"}]},
                "env": self.pod_env()}
            if env.get("REGISTRY_ID"):
                body["registry"] = env["REGISTRY_ID"]
            try:
                self.say(f"Neuer Pod mit {gpu} wird angelegt.")
                return self.call("POST", "/pods", body)
            except ApiProblem as error:
                if error.status in (401, 402, 409, 422):
                    raise  # Another GPU would not change that.
                problem = error
                self.say(f"{gpu}: {error}")
        raise Problem(f"Keine der GPUs ist gerade frei. Letzte Antwort: {problem}")

    def start(self, wait=2400, step=5):
        with self.lock:
            self.busy, self.cancelled = True, False
            try:
                return self._wait(self.boot(), wait, step)
            finally:
                self.busy = False

    def _wait(self, pod, wait, step):
        begun, said = time.monotonic(), None
        while time.monotonic() - begun < wait:
            if self.cancelled:
                # stop() may have come before this pod was in RunPod's list.
                if self.call("GET", f"/pods/{pod['id']}")["status"] in ON:
                    self.call("POST", f"/pods/{pod['id']}/action", {"action": "stop"})
                raise Problem("Das Einschalten wurde abgebrochen; der Pod ist aus.")
            health = self.health(pod)
            if health and health["ready"]:
                self.say(f"Bereit nach {round(time.monotonic() - begun)} s.")
                return self.url(pod)
            if health and "error" in health["models"].values():
                raise Problem("Ein Modell lädt nicht; der Pod läuft noch: " + json.dumps(health["errors"]))
            if not health:
                pod = self.call("GET", f"/pods/{pod['id']}")
                if pod["status"] in ("ERROR", "EXITED", "TERMINATED") and time.monotonic() - begun > 30:
                    raise Problem(f"Der Pod ist wieder aus ({pod['status']}); siehe sein Log bei RunPod.")
            now = ", ".join(f"{k} {v}" for k, v in health["models"].items()) if health else pod["status"]
            if now != said:
                said = now
                self.say("Warten: " + now)
            time.sleep(step)
        raise Problem("Der Server wurde nicht rechtzeitig bereit; der Pod läuft noch und kostet Geld.")

    def stop(self):
        self.cancelled = True
        on = [p for p in self.pods() if p["status"] in ON]
        for pod in on:
            self.call("POST", f"/pods/{pod['id']}/action", {"action": "stop"})
            self.say(f"Pod {pod['id']} ist ausgeschaltet.")
        return len(on)

    def status(self):
        on = [p for p in self.pods() if p["status"] in ON]
        info = {"busy": self.busy, "message": self.message, "url": None, "state": "starting" if self.busy else "off"}
        if not on:
            return info
        pod = on[0]
        health = self.health(pod) if pod["status"] == "RUNNING" else None
        hours = 0.0
        if pod.get("startedAt"):
            started = datetime.fromisoformat(pod["startedAt"].replace("Z", "+00:00"))
            hours = max(0.0, (datetime.now(timezone.utc) - started).total_seconds() / 3600)
        state = "starting"
        if health:
            state = ("ready" if health["ready"] else "training" if health["training"]
                     else "error" if "error" in health["models"].values() else "starting")
        return {**info, "state": state, "url": self.url(pod), "health": health, "hours": round(hours, 3),
                "cost": round(hours * pod["cost"], 4), "gpu": (pod.get("gpu") or {}).get("id", "")}

    def server(self, method, path, body=None):
        on = [p for p in self.pods() if p["status"] == "RUNNING"]
        if not on:
            raise Problem("Der Server ist aus.")
        try:
            return get_json(self.url(on[0]) + path, method, body,
                            {"Authorization": "Bearer " + self.env["ADMIN_KEY"]})
        except urllib.error.HTTPError as error:
            raise Problem(f"{error.code}: {error.read().decode(errors='replace')[:300]}") from None
        except OSError as error:
            raise Problem(f"Der Server antwortet nicht ({type(error).__name__}).") from None


class Panel(http.server.BaseHTTPRequestHandler):
    control = None
    FILES = {"/": ("index.html", "text/html; charset=utf-8"),
             "/recorder-worklet.js": ("recorder-worklet.js", "text/javascript"),
             "/Vazir.woff2": ("Vazir.woff2", "font/woff2")}

    def log_message(self, *_):
        pass

    def answer(self, code, data, kind="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        """The status holds the admin key: only this page, under its own name, gets it (no DNS rebinding). A foreign
        page cannot send X-Panel without a CORS permission, which is never given."""
        port = self.server.server_address[1]
        return (self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("X-Panel") == "1")

    def do_GET(self):
        if self.path in self.FILES:
            name, kind = self.FILES[self.path]
            return self.answer(200, (STATIC / name).read_bytes(), kind)
        if self.path == "/control/status" and self.allowed():
            return self.answer(200, self.state())
        return self.answer(404, {"detail": "not found"})

    def state(self):
        try:
            info = self.control.status()
        except Problem as problem:
            return {"state": "unknown", "message": str(problem), "busy": self.control.busy}
        if info["state"] == "ready":
            info["key"] = self.control.env["ADMIN_KEY"]
        return info

    def do_POST(self):
        if not self.allowed():
            return self.answer(404, {"detail": "not found"})
        if self.path == "/control/start":
            if not self.control.busy:
                self.control.busy = True
                threading.Thread(target=self.start_quietly, daemon=True).start()
            return self.answer(200, {"state": "starting", "busy": True, "message": ""})
        if self.path == "/control/stop":
            try:
                self.control.stop()
            except Problem as problem:
                self.control.say(str(problem))
            return self.answer(200, self.state())
        return self.answer(404, {"detail": "not found"})

    def start_quietly(self):
        try:
            self.control.start()
        except Problem as problem:
            self.control.say(str(problem))


def main(arguments):
    command = arguments[0] if arguments else ""
    if command == "init":
        if ENV.exists():
            raise Problem("control/.env exists already; it was not touched.")
        ENV.write_text(TEMPLATE.format(key="mts_" + secrets.token_urlsafe(32)), encoding="utf-8", newline="\n")
        print("Made control/.env. Now fill in its first lines.")
        return
    if command not in ("start", "stop", "status", "panel", "train", "train-status", "train-cancel"):
        print(__doc__)
        raise SystemExit(2)
    control = Control(load_env())
    if command == "start":
        print(control.start())
    elif command == "stop":
        print("Off." if control.stop() else "Was already off.")
    elif command == "status":
        print(json.dumps(control.status(), indent=2))
    elif command == "panel":
        Panel.control = control
        print(f"http://127.0.0.1:{PORT}/  (Strg+C ends the panel, not the server)", flush=True)
        http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Panel).serve_forever()
    else:
        method, path = {"train": ("POST", "/v1/training"), "train-status": ("GET", "/v1/training"),
                        "train-cancel": ("POST", "/v1/training/cancel")}[command]
        print(json.dumps(control.server(method, path, {} if method == "POST" else None), indent=2))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Problem as problem:
        sys.exit(str(problem))
    except KeyboardInterrupt:
        pass
