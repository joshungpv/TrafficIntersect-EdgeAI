"""Edge AI pipeline: Detector -> Homography -> GreedyTracker -> ConflictNet -> Alerts."""
from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .alerts import AlertManager
from .conflict import ConflictEngine, build_scorer
from .detector import BaseDetector, build_detector
from .homography import Homography
from .sources import VideoSource
from .synth import generate as generate_synthetic
from .tracker import GreedyTracker

log = logging.getLogger("tie.pipeline")


class ModelBundle:
    """Detector + conflict scorer, built from config and swappable at runtime."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detector: BaseDetector = build_detector(cfg["detector"], cfg.get("qnn"))
        self.scorer = build_scorer(cfg["conflict"], cfg.get("qnn"))
        self.loaded_at = time.time()

    def info(self) -> dict:
        return {"detector": self.detector.info(), "conflict": self.scorer.info(), "loaded_at": self.loaded_at}


class PipelineCore:
    """Per-stream state. One instance per video stream (or WebSocket push session)."""

    def __init__(self, cfg: dict, models: ModelBundle, alerts: AlertManager | None):
        self.cfg = cfg
        self.models = models
        self.detector = models.detector.fresh()
        self.homography = Homography(cfg["homography"])
        self.tracker = GreedyTracker(cfg["tracker"])
        self.conflicts = ConflictEngine(cfg["conflict"], models.scorer)
        self.alerts = alerts
        self.frame_id = 0

    def set_models(self, models: ModelBundle):
        self.models = models
        self.detector = models.detector.fresh()
        self.conflicts = ConflictEngine(self.cfg["conflict"], models.scorer)

    def process(self, image: np.ndarray, media_ts: float, wall_ts: float, source: str = "") -> dict:
        self.frame_id += 1
        t0 = time.perf_counter()
        dets = self.detector.detect(image)
        t1 = time.perf_counter()
        grounds = [tuple(p) for p in self.homography.project([d.bottom_center for d in dets])]
        t2 = time.perf_counter()
        tracks = self.tracker.update(dets, grounds, media_ts)
        t3 = time.perf_counter()
        hits = self.conflicts.evaluate(tracks)
        t4 = time.perf_counter()
        new_alerts = self.alerts.process(hits, self.frame_id, wall_ts, source) if self.alerts else []
        t5 = time.perf_counter()
        return {
            "type": "result",
            "frame_id": self.frame_id,
            "ts": round(wall_ts, 3),
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "detections": len(dets),
            "tracks": [t.to_dict() for t in tracks if t.confirmed],
            "conflicts": [
                {
                    "track_ids": [c.a.track_id, c.b.track_id],
                    "score": round(c.score, 3),
                    "ttc_s": round(c.ttc_s, 2),
                    "min_distance_m": round(c.min_distance_m, 2),
                    "meeting_point": [round(c.meeting_point[0], 2), round(c.meeting_point[1], 2)],
                }
                for c in hits
            ],
            "alerts": new_alerts,
            "latency_ms": {
                "detector": round((t1 - t0) * 1000, 1),
                "homography": round((t2 - t1) * 1000, 2),
                "tracker": round((t3 - t2) * 1000, 2),
                "conflict": round((t4 - t3) * 1000, 2),
                "alerts": round((t5 - t4) * 1000, 2),
                "total": round((t5 - t0) * 1000, 1),
            },
        }


def encode_jpeg(image: np.ndarray, max_width: int, quality: int) -> str:
    h, w = image.shape[:2]
    if max_width and w > max_width:
        s = max_width / w
        image = cv2.resize(image, (max_width, int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def models_signature(directory: str) -> tuple:
    p = Path(directory)
    if not p.is_dir():
        return ()
    return tuple(sorted((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in p.iterdir() if f.is_file()))


class Pipeline:
    """Runs the main stream in a thread and fans results out to listeners."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.alerts = AlertManager(cfg["alerts"], cfg["conflict"])
        self.models = ModelBundle(cfg)
        self.core = PipelineCore(cfg, self.models, self.alerts)
        self.source: VideoSource | None = None
        self._listeners: list[Callable[[dict], None]] = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps_times: deque[float] = deque(maxlen=60)
        self.last_result: dict | None = None
        self.last_error: str | None = None
        self.started_at = time.time()
        self.frames_processed = 0
        self._models_sig = models_signature(cfg["models"]["dir"])

    # ---- listeners -------------------------------------------------------
    def add_listener(self, fn: Callable[[dict], None]):
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict], None]):
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def _emit(self, msg: dict):
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(msg)
            except Exception:  # pragma: no cover
                log.exception("listener failed")

    # ---- lifecycle -------------------------------------------------------
    def _prepare_source_cfg(self, scfg: dict) -> dict:
        if scfg.get("type", "file") == "file" and scfg.get("generate_if_missing", True):
            uri = Path(scfg.get("uri", ""))
            if uri.suffix and not uri.exists():
                log.info("no video at %s, generating a synthetic intersection video", uri)
                generate_synthetic(uri)
        return scfg

    def start(self):
        self.source = VideoSource(self._prepare_source_cfg(self.cfg["source"])).start()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self.source:
            self.source.stop()
        if self._thread:
            self._thread.join(timeout=5)

    def switch_source(self, scfg: dict):
        new_cfg = dict(self.cfg["source"])
        new_cfg.update({k: v for k, v in scfg.items() if v is not None})
        new_src = VideoSource(self._prepare_source_cfg(new_cfg))
        with self._lock:
            old = self.source
            self.cfg["source"] = new_cfg
            self.source = new_src.start()
            self.core = PipelineCore(self.cfg, self.models, self.alerts)
        if old:
            old.stop()

    def reload_models(self) -> dict:
        """Rebuild detector and scorer from the current config (e.g. after a new model file)."""
        bundle = ModelBundle(self.cfg)  # raises on a broken model; the old one keeps running
        with self._lock:
            self.models = bundle
            self.core.set_models(bundle)
        self._models_sig = models_signature(self.cfg["models"]["dir"])
        log.info("models reloaded: %s", bundle.info())
        return bundle.info()

    def update_runtime(self, section: str, values: dict):
        allowed = {
            "detector": {"conf_threshold", "iou_threshold"},
            "conflict": {"threshold", "ttc_threshold_s", "min_distance_m", "cooldown_s", "min_speed_mps"},
            "pipeline": {"process_fps", "preview_max_width", "jpeg_quality", "send_frames"},
        }
        if section not in allowed:
            raise KeyError(section)
        bad = set(values) - allowed[section]
        if bad:
            raise KeyError(", ".join(sorted(bad)))
        self.cfg[section].update(values)
        if section == "detector":
            det = self.models.detector
            if hasattr(det, "conf"):
                det.conf = float(self.cfg["detector"]["conf_threshold"])
                det.iou = float(self.cfg["detector"]["iou_threshold"])
        if section == "conflict":
            with self._lock:
                self.core.conflicts = ConflictEngine(self.cfg["conflict"], self.models.scorer)
                self.alerts.cooldown = float(self.cfg["conflict"]["cooldown_s"])

    def _maybe_watch_models(self, now: float, state: dict):
        mcfg = self.cfg["models"]
        if not mcfg.get("watch", True) or now - state.get("t", 0) < float(mcfg.get("watch_interval_s", 5)):
            return
        state["t"] = now
        sig = models_signature(mcfg["dir"])
        if sig != self._models_sig:
            log.info("models directory changed, reloading")
            self._models_sig = sig
            try:
                self.reload_models()
                self.last_error = None
            except Exception as exc:
                self.last_error = f"model reload failed: {exc}"
                log.error(self.last_error)

    def _run(self):
        last_index = -1
        last_src = None
        watch_state: dict = {}
        next_t = time.time()
        while not self._stop.is_set():
            pcfg = self.cfg["pipeline"]
            period = 1.0 / max(1.0, float(pcfg.get("process_fps", 15)))
            now = time.time()
            if now < next_t:
                time.sleep(min(next_t - now, 0.05))
                continue
            next_t = max(next_t + period, now)
            self._maybe_watch_models(now, watch_state)
            with self._lock:
                src, core = self.source, self.core
            if src is not last_src:  # source switched: frame numbering starts again
                last_src, last_index = src, -1
            frame = src.latest(after_index=last_index, timeout=0.5) if src else None
            if frame is None:
                continue
            last_index = frame.index
            try:
                result = core.process(frame.image, frame.media_ts, time.time(), source=src.uri)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"pipeline error: {exc}"
                log.exception("pipeline error")
                continue
            finally:
                src.mark_consumed(frame.index)
            self.frames_processed += 1
            self._fps_times.append(time.time())
            result["fps"] = round(self.fps, 1)
            result["active_alerts"] = len(self.alerts.active())
            self.last_result = {k: v for k, v in result.items() if k != "jpeg"}
            if pcfg.get("send_frames", True):
                result["jpeg"] = encode_jpeg(frame.image, int(pcfg.get("preview_max_width", 960)), int(pcfg.get("jpeg_quality", 70)))
                result["preview_scale"] = (
                    min(1.0, int(pcfg.get("preview_max_width", 960)) / frame.image.shape[1])
                    if pcfg.get("preview_max_width")
                    else 1.0
                )
            self._emit(result)

    @property
    def fps(self) -> float:
        if len(self._fps_times) < 2:
            return 0.0
        span = self._fps_times[-1] - self._fps_times[0]
        return (len(self._fps_times) - 1) / span if span > 0 else 0.0

    def stats(self) -> dict:
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "frames_processed": self.frames_processed,
            "fps": round(self.fps, 2),
            "alerts_total": self.alerts.total,
            "last_latency_ms": (self.last_result or {}).get("latency_ms"),
            "last_error": self.last_error,
        }
