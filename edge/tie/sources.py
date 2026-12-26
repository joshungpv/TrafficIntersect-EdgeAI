"""Video sources: file, RTSP and USB camera, read in a background thread.

``latest()`` always returns the newest frame, so a slow pipeline drops frames
instead of falling behind a live camera.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("tie.sources")

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


@dataclass
class Frame:
    image: np.ndarray
    index: int
    media_ts: float  # seconds, video time for files, wall time for live sources
    wall_ts: float


def open_capture(kind: str, uri: str, cfg: dict) -> cv2.VideoCapture:
    if kind == "usb":
        dev: int | str = int(uri) if str(uri).isdigit() else uri
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if os.name != "nt" else cv2.VideoCapture(dev)
        if cfg.get("width"):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["width"]))
        if cfg.get("height"):
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["height"]))
        if cfg.get("fps"):
            cap.set(cv2.CAP_PROP_FPS, int(cfg["fps"]))
        return cap
    if kind == "rtsp":
        return cv2.VideoCapture(uri, cv2.CAP_FFMPEG)
    return cv2.VideoCapture(uri)


class VideoSource:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.kind = str(cfg.get("type", "file")).lower()
        if self.kind not in ("file", "rtsp", "usb"):
            raise ValueError(f"unknown source type: {self.kind}")
        self.uri = str(cfg.get("uri", ""))
        self.loop = bool(cfg.get("loop", True))
        self.realtime = bool(cfg.get("realtime", True))
        self.reconnect_s = float(cfg.get("reconnect_s", 3.0))
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = "idle"
        self.error: str | None = None
        self.fps = 0.0
        self.size: tuple[int, int] | None = None
        self.frames_read = 0
        self.ended = False

    def start(self):
        self._thread = threading.Thread(target=self._run, name=f"source-{self.kind}", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=5)

    def latest(self, after_index: int = -1, timeout: float = 1.0) -> Frame | None:
        """Wait for a frame newer than ``after_index``."""
        deadline = time.time() + timeout
        with self._cond:
            while not self._stop.is_set():
                f = self._frame
                if f is not None and f.index > after_index:
                    return f
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    def _publish(self, img: np.ndarray, media_ts: float):
        self.frames_read += 1
        with self._cond:
            self._frame = Frame(img, self.frames_read, media_ts, time.time())
            self._cond.notify_all()

    def _run(self):
        while not self._stop.is_set():
            self.status = "connecting"
            cap = open_capture(self.kind, self.uri, self.cfg)
            if not cap.isOpened():
                self.status = "error"
                self.error = f"cannot open {self.kind} source: {self.uri}"
                log.warning(self.error)
                cap.release()
                if self._stop.wait(self.reconnect_s):
                    break
                continue
            self.error = None
            self.status = "running"
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            self.fps = native_fps if 1.0 <= native_fps <= 240.0 else 25.0
            frame_period = 1.0 / self.fps
            t0 = time.time()
            n = 0
            log.info("source %s opened (%s, %.1f fps)", self.kind, self.uri, self.fps)
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok or img is None:
                    break
                if self.size is None or self.size != (img.shape[1], img.shape[0]):
                    self.size = (img.shape[1], img.shape[0])
                if self.kind == "file":
                    media_ts = n * frame_period
                    n += 1
                    if self.realtime:
                        delay = t0 + media_ts - time.time()
                        if delay > 0:
                            time.sleep(delay)
                    else:
                        # offline mode: wait until the pipeline consumed the last frame
                        self._wait_consumed()
                else:
                    media_ts = time.time()
                self._publish(img, media_ts)
            cap.release()
            if self._stop.is_set():
                break
            if self.kind == "file":
                if self.loop:
                    log.info("video ended, looping")
                    continue
                self.status = "ended"
                self.ended = True
                break
            self.status = "reconnecting"
            log.warning("source %s lost, reconnecting in %.1fs", self.uri, self.reconnect_s)
            if self._stop.wait(self.reconnect_s):
                break

    # offline (non-realtime) mode support
    _consumed = -1

    def mark_consumed(self, index: int):
        self._consumed = index
        with self._cond:
            self._cond.notify_all()

    def _wait_consumed(self):
        with self._cond:
            while not self._stop.is_set() and self._frame is not None and self._consumed < self._frame.index:
                self._cond.wait(0.5)

    def info(self) -> dict:
        return {
            "type": self.kind,
            "uri": self.uri,
            "status": self.status,
            "error": self.error,
            "fps": round(self.fps, 2),
            "size": list(self.size) if self.size else None,
            "frames_read": self.frames_read,
        }
