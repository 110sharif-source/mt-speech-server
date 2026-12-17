"""The API. Everything but / and /health needs "Authorization: Bearer <key>"."""
import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import accurate, dataset, glossary, keys, live, models, store
from .power import Idle
from .stream import Stream
from .training import Refused, Training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("speech")
STATIC = Path(__file__).resolve().parent.parent / "static"


class Service:
    """Both models and their state: "downloading", "loading", "ready", "paused" (training) or "error"."""

    def __init__(self):
        self.accurate, self.live, self.idle = accurate.Accurate(), live.LiveServer(), Idle()
        self.state = {"live": "waiting", "accurate": "waiting"}
        self.errors, self.begun, self.ready_after, self.loop, self.trainer = {}, time.monotonic(), None, None, None

    @property
    def ready(self):
        return all(value == "ready" for value in self.state.values())

    @property
    def training(self):
        return bool(self.trainer and self.trainer.running)

    def touch(self):
        self.idle.touch()

    def _bring(self, name, steps):
        try:
            for state, step in steps:
                self.state[name] = state
                step()
            self.state[name] = "ready"
        except Exception as error:
            logger.exception("%s model failed", name)
            self.state[name], self.errors[name] = "error", str(error)[:300]

    def _warm(self):
        asyncio.run_coroutine_threadsafe(live.warm_up(), self.loop).result(90)

    def load(self):
        """Both at the same time; returns when both are ready or have failed."""
        self.errors = {}
        threads = [
            threading.Thread(target=self._bring, args=("live", [
                ("downloading", models.fetch_live), ("loading", self.live.start), ("loading", self.live.wait_ready),
                ("loading", self._warm)])),
            threading.Thread(target=self._bring, args=("accurate", [
                ("downloading", models.fetch_accurate), ("loading", self.accurate.start)]))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.touch()
        if self.ready and self.ready_after is None:
            self.ready_after = round(time.monotonic() - self.begun)
            logger.info("ready after %s s", self.ready_after)

    def pause(self):
        self.state = {"live": "paused", "accurate": "paused"}
        self.live.stop()
        self.accurate.stop()

    def resume(self):
        self.load()

    async def watch(self):
        failures = 0
        while True:
            await asyncio.sleep(10)
            loading = any(v in ("waiting", "downloading", "loading") for v in self.state.values())
            # A start that hangs must not keep the pod on for ever.
            await asyncio.to_thread(self.idle.check,
                                    self.training or (loading and time.monotonic() - self.begun < 3600))
            if self.state["live"] == "ready" and not self.training and not self.live.alive():
                failures += 1
                logger.error("vLLM stopped by itself (%s)", failures)
                if failures > 3:
                    self.state["live"], self.errors["live"] = "error", "vLLM keeps stopping; see the pod's log"
                else:
                    self.state["live"] = "loading"
                    threading.Thread(target=self.load, daemon=True).start()


service = None


@asynccontextmanager
async def lifespan(_):
    global service
    store.prepare()
    service = Service()
    service.loop = asyncio.get_running_loop()
    service.trainer = Training(service)
    threading.Thread(target=service.load, daemon=True).start()
    watcher = asyncio.create_task(service.watch())
    yield
    watcher.cancel()
    service.trainer.cancel()
    service.live.stop()


app = FastAPI(title="Speech server", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware, allow_methods=["*"], allow_headers=["Authorization", "Content-Type"],
    allow_origins=[o for o in os.environ.get(
        "ALLOWED_ORIGINS", "http://127.0.0.1:4290,http://localhost:4290").split(",") if o])


@app.exception_handler(ValueError)
async def bad_value(_, error):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail": str(error)[:300]}, 400)


def user(request: Request):
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    found = keys.check(key) if scheme.lower() == "bearer" else None
    if not found:
        raise HTTPException(401, "unauthorized")
    return found


def caller(found=Depends(user)):
    service.touch()
    return found


def admin(found=Depends(caller)):
    if not found["admin"]:
        raise HTTPException(403, "admin key needed")
    return found


def gone_if_not(found):
    if not found:
        raise HTTPException(404, "not found")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/recorder-worklet.js", include_in_schema=False)
def worklet():
    return FileResponse(STATIC / "recorder-worklet.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})


@app.get("/Vazir.woff2", include_in_schema=False)
def persian_font():
    return FileResponse(STATIC / "Vazir.woff2", media_type="font/woff2", headers={"Cache-Control": "max-age=86400"})


@app.get("/health")
def health():
    """Open and without secrets; does not count as use."""
    return {"ready": service.ready, "training": service.training, "models": dict(service.state),
            "errors": dict(service.errors), "accurate_version": service.accurate.version,
            "ready_after_s": service.ready_after, "stops_in_s": service.idle.left(),
            "auto_stop_problem": service.idle.problem}


@app.websocket("/v1/stream")
async def stream(socket: WebSocket):
    await Stream(socket, service).run()


@app.get("/v1/glossary")
def glossary_list(language: str = "de", _=Depends(caller)):
    return {"terms": glossary.terms(language), "replacements": glossary.replacements(language)}


@app.post("/v1/glossary")
def glossary_add(body: dict = Body(), language: str = "de", _=Depends(caller)):
    return {"terms": glossary.add(body.get("terms"), language)}


@app.delete("/v1/glossary")
def glossary_remove(term: str, language: str = "de", _=Depends(caller)):
    gone_if_not(glossary.remove(term, language))
    return {"ok": True}


@app.post("/v1/replacements")
def replacement_set(body: dict = Body(), language: str = "de", _=Depends(caller)):
    return {"replacements": glossary.set_replacement(body.get("from"), body.get("to"), language)}


@app.delete("/v1/replacements")
def replacement_remove(source: str, language: str = "de", _=Depends(caller)):
    gone_if_not(glossary.remove_replacement(source, language))
    return {"ok": True}


@app.get("/v1/corrections")
def corrections(found=Depends(caller)):
    rows = [row for row in dataset.rows() if found["admin"] or row["user"] == found["name"]]
    return {"corrections": rows, "train": sum(r["set"] == "train" for r in rows),
            "test": sum(r["set"] == "test" for r in rows)}


@app.put("/v1/corrections/{key}")
def correction_save(key: str, body: dict = Body(), found=Depends(caller)):
    try:
        row = dataset.save_correction(key, body.get("text"), found["name"], found["admin"])
    except KeyError:
        raise HTTPException(404, "this sentence is no longer kept") from None
    return {"correction": row}


@app.get("/v1/corrections/{key}/audio")
def correction_audio(key: str, found=Depends(caller)):
    row = next((r for r in dataset.rows() if r["id"] == key and (found["admin"] or r["user"] == found["name"])), None)
    gone_if_not(row)
    return FileResponse(store.DATA / row["audio"], media_type="audio/wav")


@app.delete("/v1/corrections/{key}")
def correction_remove(key: str, _=Depends(admin)):
    gone_if_not(dataset.delete(key))
    return {"ok": True}


@app.post("/v1/training", status_code=202)
def training_start(body: dict = Body(default={}), _=Depends(admin)):
    try:
        return service.trainer.start(body.get("epochs", 4), body.get("learning_rate", 1e-4))
    except Refused as error:
        raise HTTPException(409, str(error)) from None


@app.get("/v1/training")
def training_state(_=Depends(user)):  # Watching a training is not use.
    return {"training": service.trainer.job}


@app.post("/v1/training/cancel")
def training_cancel(_=Depends(admin)):
    gone_if_not(service.trainer.cancel())
    return {"ok": True}


@app.get("/v1/models")
def model_list(_=Depends(caller)):
    return {"versions": accurate.versions()}


@app.post("/v1/models/{version}/activate")
def model_activate(version: str, _=Depends(admin)):
    if not service.ready:
        raise HTTPException(409, "the models are not loaded")
    try:
        accurate.version_dir(version)
    except KeyError:
        raise HTTPException(404, "not found") from None
    previous = service.accurate.version
    accurate.set_active(version)
    try:
        service.accurate.start()
    except Exception:
        accurate.set_active(previous)
        service.accurate.start()
        raise HTTPException(500, "this version could not be loaded; the previous one is active again") from None
    return {"active": service.accurate.version}


@app.get("/v1/settings")
def settings_read(_=Depends(caller)):
    return store.settings()


@app.put("/v1/settings")
def settings_write(body: dict = Body(), _=Depends(admin)):
    return store.update_settings(body)


@app.get("/v1/keys")
def key_list(_=Depends(admin)):
    return {"keys": keys.listing()}


@app.post("/v1/keys", status_code=201)
def key_create(body: dict = Body(), _=Depends(admin)):
    return {"key": keys.create(body.get("name"), bool(body.get("admin")))}


@app.delete("/v1/keys")
def key_remove(name: str, _=Depends(admin)):
    gone_if_not(keys.remove(name))
    return {"ok": True}
