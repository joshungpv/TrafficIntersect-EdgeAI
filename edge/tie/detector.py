"""Object detectors.

* :class:`YoloDetector` - runs a YOLO ONNX model (YOLO26/YOLOv10 end-to-end
  output or classic YOLOv8/11 output with NMS) on the ``onnx`` or ``qnn``
  backend.
* :class:`MotionDetector` - background subtraction, needs no model. It keeps
  the whole system usable before a model has been trained.
"""
from __future__ import annotations

import ast
import logging
import threading

import cv2
import numpy as np

from .backends import Session, resolve_backend
from .types import Detection

log = logging.getLogger("tie.detector")

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def letterbox(img: np.ndarray, size: int, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to ``size`` x ``size``."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    pad_w, pad_h = size - nw, size - nh
    left, top = pad_w // 2, pad_h // 2
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def parse_names(metadata: dict) -> list[str]:
    raw = metadata.get("names")
    if not raw:
        return []
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    return []


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou_threshold)
    return np.array(idx, dtype=np.int64).reshape(-1)


def postprocess_yolo(
    output: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int = 300,
) -> np.ndarray:
    """Turn a raw YOLO output into ``[N, 6]`` rows of ``x1 y1 x2 y2 score cls`` in
    model-input pixels.

    Supported layouts (batch dim first):
      * ``[1, N, 6]`` end-to-end (YOLO26 / YOLOv10, no NMS needed)
      * ``[1, 4+nc, A]`` classic YOLOv8/YOLO11 (cx cy w h + class scores)
      * ``[1, A, 4+nc]`` the same, transposed
    """
    out = np.asarray(output)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {output.shape}")

    if out.shape[1] == 6 and out.shape[0] <= 1000:
        det = out[out[:, 4] >= conf_threshold]
        det = det[np.argsort(-det[:, 4])][:max_det]
        return det.astype(np.float32)

    # classic: make it [A, 4+nc] where A (anchors) is the long side
    if out.shape[0] < out.shape[1]:
        out = out.T
    boxes_cxcywh = out[:, :4]
    cls_scores = out[:, 4:]
    if cls_scores.shape[1] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), cls_ids]
    keep = scores >= conf_threshold
    boxes_cxcywh, scores, cls_ids = boxes_cxcywh[keep], scores[keep], cls_ids[keep]
    if len(scores) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    cx, cy, w, h = boxes_cxcywh.T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    # class-aware NMS by offsetting boxes per class
    offset = cls_ids[:, None].astype(np.float32) * 4096.0
    idx = nms(boxes + offset, scores, iou_threshold)[:max_det]
    return np.concatenate([boxes[idx], scores[idx, None], cls_ids[idx, None].astype(np.float32)], axis=1).astype(
        np.float32
    )


class BaseDetector:
    name = "base"
    stateful = False

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def info(self) -> dict:
        return {"backend": self.name}

    def fresh(self) -> "BaseDetector":
        """Return an instance safe to use from another session.

        Stateless detectors share the loaded model; stateful ones (motion) copy.
        """
        return self


class YoloDetector(BaseDetector):
    def __init__(self, cfg: dict, backend: str, qnn_cfg: dict | None = None):
        self.cfg = cfg
        self.name = backend
        self.session = Session(cfg["model_path"], backend, qnn_cfg)
        shape = self.session.input_shape
        size = cfg.get("input_size", 640)
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            size = int(shape[2])
        self.input_size = size
        self.nhwc = len(shape) == 4 and shape[-1] == 3 and shape[1] != 3
        names = list(cfg.get("class_names") or []) or parse_names(self.session.metadata) or COCO_NAMES
        self.class_names = names
        keep = cfg.get("keep_classes") or []
        self.keep = set(keep) if keep else None
        self.conf = float(cfg.get("conf_threshold", 0.35))
        self.iou = float(cfg.get("iou_threshold", 0.5))
        self.max_det = int(cfg.get("max_detections", 300))
        self._lock = threading.Lock()

    def preprocess(self, frame_bgr: np.ndarray):
        img, r, pad = letterbox(frame_bgr, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        dtype = self.session.input_dtype
        if dtype in (np.float32, np.float16):
            x = img.astype(np.float32) / 255.0
            x = x.astype(dtype)
        else:
            x = img.astype(dtype)
        if not self.nhwc:
            x = x.transpose(2, 0, 1)
        return np.ascontiguousarray(x[None]), r, pad

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        x, r, (left, top) = self.preprocess(frame_bgr)
        with self._lock:
            outputs = self.session.run(x)
        rows = postprocess_yolo(outputs[0], self.conf, self.iou, self.max_det)
        h, w = frame_bgr.shape[:2]
        dets: list[Detection] = []
        for x1, y1, x2, y2, score, cls in rows:
            cls_id = int(cls)
            name = self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else str(cls_id)
            if self.keep is not None and name not in self.keep:
                continue
            x1 = float(np.clip((x1 - left) / r, 0, w - 1))
            x2 = float(np.clip((x2 - left) / r, 0, w - 1))
            y1 = float(np.clip((y1 - top) / r, 0, h - 1))
            y2 = float(np.clip((y2 - top) / r, 0, h - 1))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            dets.append(Detection(x1, y1, x2, y2, float(score), cls_id, name))
        return dets

    def info(self) -> dict:
        info = self.session.info()
        info.update({"input_size": self.input_size, "num_classes": len(self.class_names), "keep_classes": sorted(self.keep or [])})
        return info


class MotionDetector(BaseDetector):
    """Moving-object detector with OpenCV MOG2. No model required."""

    name = "motion"
    stateful = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        m = cfg.get("motion", {}) or {}
        self.min_area = float(m.get("min_area", 400))
        self.scale = float(m.get("scale", 0.5))
        self.history = int(m.get("history", 300))
        self.var_threshold = float(m.get("var_threshold", 32))
        self.bg = cv2.createBackgroundSubtractorMOG2(history=self.history, varThreshold=self.var_threshold, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        small = cv2.resize(frame_bgr, None, fx=self.scale, fy=self.scale) if self.scale != 1.0 else frame_bgr
        mask = self.bg.apply(small)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # drop shadows (127)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        min_area = self.min_area * self.scale * self.scale
        for c in contours:
            if cv2.contourArea(c) < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            s = 1.0 / self.scale
            dets.append(Detection(x * s, y * s, (x + w) * s, (y + h) * s, 0.5, -1, "moving"))
        return dets

    def fresh(self) -> "MotionDetector":
        return MotionDetector(self.cfg)

    def info(self) -> dict:
        return {"backend": "motion", "model_path": None, "note": "background subtraction, no model loaded"}


def build_detector(cfg: dict, qnn_cfg: dict | None = None) -> BaseDetector:
    backend = resolve_backend(cfg.get("backend", "auto"), cfg.get("model_path", ""), fallback="motion")
    if backend == "motion":
        return MotionDetector(cfg)
    if backend in ("onnx", "qnn"):
        return YoloDetector(cfg, backend, qnn_cfg)
    raise ValueError(f"unknown detector backend: {backend}")
