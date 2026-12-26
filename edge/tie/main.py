"""FastAPI server: REST API, WebSocket /ws/infer and the Web UI."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .backends import ort_available_providers
from .config import load_config
from .pipeline import Pipeline, PipelineCore

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tie.api")

STATIC = Path(__file__).parent / "static"


class SourceIn(BaseModel):
    type: str
    uri: str
    loop: bool | None = None
    realtime: bool | None = None
    width: int | None = None
    height: int | None = None
    fps: int | None = None


class RuntimeIn(BaseModel):
    section: str
    values: dict


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode image (send JPEG or PNG bytes)")
    return img


def create_app(cfg: dict | None = None, start_pipeline: bool = True) -> FastAPI:
    cfg = cfg or load_config()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.loop = asyncio.get_running_loop()
        pipe = Pipeline(cfg)
        app.state.pipeline = pipe
        if start_pipeline:
            pipe.start()
        yield
        pipe.stop()

    app = FastAPI(title="TrafficIntersect-EdgeAI", version=__version__, lifespan=lifespan)

    def pipe() -> Pipeline:
        return app.state.pipeline

    # ---- REST ------------------------------------------------------------
    @app.get("/api/health")
    def health():
        p = pipe()
        src = p.source.info() if p.source else None
        ok = bool(src) and src["status"] in ("running", "ended") and p.last_error is None
        return {
            "status": "ok" if ok else "degraded",
            "version": __version__,
            "source": src,
            "models": {"detector": p.models.detector.info().get("backend"), "conflict": p.models.scorer.info().get("backend")},
            "onnxruntime_providers": ort_available_providers(),
            "stats": p.stats(),
        }

    @app.get("/api/config")
    def get_config():
        return copy.deepcopy(pipe().cfg)

    @app.patch("/api/config")
    def patch_config(body: RuntimeIn):
        try:
            pipe().update_runtime(body.section, body.values)
        except KeyError as exc:
            raise HTTPException(400, f"not adjustable at runtime: {exc}") from exc
        return pipe().cfg[body.section]

    @app.get("/api/stats")
    def stats():
        return pipe().stats()

    @app.get("/api/models")
    def models():
        return pipe().models.info()

    @app.post("/api/models/reload")
    def reload_models():
        try:
            return pipe().reload_models()
        except Exception as exc:
            raise HTTPException(500, f"reload failed, previous models kept: {exc}") from exc

    @app.get("/api/source")
    def get_source():
        return pipe().source.info() if pipe().source else {}

    @app.post("/api/source")
    def set_source(body: SourceIn):
        if body.type not in ("file", "rtsp", "usb"):
            raise HTTPException(400, "type must be file, rtsp or usb")
        pipe().switch_source(body.model_dump())
        return pipe().source.info()

    @app.get("/api/alerts")
    def alerts(limit: int = Query(100, ge=1, le=1000), since: float | None = None, level: str | None = None):
        return {"alerts": pipe().alerts.recent(limit, since, level), "total": pipe().alerts.total}

    @app.get("/api/alerts/files")
    def alert_files():
        return {"files": pipe().alerts.files()}

    @app.get("/api/alerts/export")
    def alert_export():
        files = pipe().alerts.files()
        if not files:
            raise HTTPException(404, "no alerts written yet")
        return FileResponse(pipe().alerts.dir / files[-1], media_type="application/x-ndjson", filename=files[-1])

    @app.get("/api/alerts/files/{name}")
    def alert_file(name: str):
        if "/" in name or not name.startswith("alerts-") or not name.endswith(".jsonl"):
            raise HTTPException(400, "bad file name")
        path = pipe().alerts.dir / name
        if not path.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(path, media_type="application/x-ndjson", filename=name)

    @app.get("/api/last")
    def last():
        return pipe().last_result or {}

    @app.post("/api/infer")
    async def infer(file: UploadFile = File(...)):
        """Detect objects in one image (no tracking, no alerts)."""
        try:
            img = decode_image(await file.read())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        det = pipe().models.detector.fresh()
        t0 = time.perf_counter()
        dets = await asyncio.to_thread(det.detect, img)
        return {
            "image_size": [img.shape[1], img.shape[0]],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "detections": [
                {"bbox": [round(v, 1) for v in d.bbox], "score": round(d.score, 3), "cls": d.cls_name, "cls_id": d.cls_id}
                for d in dets
            ],
        }

    # ---- WebSocket ---------------------------------------------------------
    @app.websocket("/ws/infer")
    async def ws_infer(ws: WebSocket):
        """Stream mode (default): the server pushes one JSON result per processed
        frame of the main source (with a base64 JPEG in ``jpeg``).

        Push mode (``?mode=push``): the client sends JPEG/PNG frames as binary
        messages and gets back one JSON result each, with its own tracker
        and alerts.
        """
        await ws.accept()
        mode = ws.query_params.get("mode", "stream")
        p = pipe()
        loop = app.state.loop
        if mode == "push":
            core = PipelineCore(p.cfg, p.models, p.alerts)
            try:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    data = msg.get("bytes")
                    if data is None:
                        if msg.get("text") == "ping":
                            await ws.send_text(json.dumps({"type": "pong"}))
                        continue
                    try:
                        img = decode_image(data)
                    except ValueError as exc:
                        await ws.send_text(json.dumps({"type": "error", "error": str(exc)}))
                        continue
                    now = time.time()
                    result = await asyncio.to_thread(core.process, img, now, now, "ws-push")
                    await ws.send_text(json.dumps(result))
            except WebSocketDisconnect:
                pass
            return

        queue: asyncio.Queue = asyncio.Queue(maxsize=2)

        def put(msg: dict):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(msg)

        def listener(msg: dict):
            loop.call_soon_threadsafe(put, msg)

        p.add_listener(listener)
        await ws.send_text(json.dumps({"type": "hello", "version": __version__, "models": p.models.info(), "source": p.source.info() if p.source else None}))

        async def reader():
            # keep reading so disconnects are noticed; accept "ping"
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if msg.get("text") == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))

        reader_task = asyncio.create_task(reader())
        try:
            while True:
                get_task = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait({get_task, reader_task}, return_when=asyncio.FIRST_COMPLETED)
                if reader_task in done:
                    get_task.cancel()
                    break
                await ws.send_text(json.dumps(get_task.result()))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            p.remove_listener(listener)
            if reader_task.done():
                if not reader_task.cancelled():
                    reader_task.exception()  # mark as retrieved
            else:
                reader_task.cancel()

    # ---- Web UI ------------------------------------------------------------
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(FileNotFoundError)
    async def fnf(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    return app


def app_factory() -> FastAPI:
    return create_app()
