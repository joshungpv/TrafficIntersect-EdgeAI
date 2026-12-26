"""Load configuration from YAML, then apply environment overrides.

Environment overrides use the prefix ``TIE__`` and a double underscore between
levels, e.g. ``TIE__DETECTOR__BACKEND=onnx`` or ``TIE__SOURCE__URI=rtsp://...``.
Values are parsed as YAML scalars, so ``true``, ``15`` and ``[1, 2]`` work.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "source": {
        "type": "file",  # file | rtsp | usb
        "uri": "/data/videos/sample.mp4",
        "loop": True,
        "realtime": True,  # pace video files at their native fps
        "width": 0,  # usb only, 0 = driver default
        "height": 0,
        "fps": 0,
        "reconnect_s": 3.0,
        "generate_if_missing": True,  # make a synthetic intersection video
    },
    "pipeline": {
        "process_fps": 15,
        "preview_max_width": 960,
        "jpeg_quality": 70,
        "send_frames": True,
    },
    "models": {
        "dir": "/models",
        "watch": True,  # reload when files in models.dir change
        "watch_interval_s": 5.0,
    },
    "detector": {
        "backend": "auto",  # auto | motion | onnx | qnn
        "model_path": "/models/yolo26n.onnx",
        "input_size": 640,
        "conf_threshold": 0.35,
        "iou_threshold": 0.5,
        "max_detections": 300,
        "class_names": [],  # empty = read from model metadata, else COCO
        "keep_classes": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        "motion": {"min_area": 400, "history": 300, "var_threshold": 32, "scale": 0.5},
    },
    "qnn": {
        "backend_path": "libQnnHtp.so",
        "htp_performance_mode": "burst",
        "extra_options": {},
    },
    "homography": {
        "image_points": [],  # [[u, v], ...] pixels, >= 4 points
        "world_points": [],  # [[x, y], ...] meters on the ground plane
        "meters_per_pixel": 0.05,  # fallback when no points are given
    },
    "tracker": {
        "iou_threshold": 0.25,
        "max_center_distance_m": 4.0,
        "max_age": 15,
        "min_hits": 3,
        "history": 30,
        "velocity_window": 8,
    },
    "conflict": {
        "backend": "auto",  # auto | heuristic | onnx | qnn
        "model_path": "/models/conflictnet.onnx",
        "threshold": 0.6,
        "horizon_s": 4.0,
        "ttc_threshold_s": 3.0,
        "min_distance_m": 2.5,
        "min_speed_mps": 0.8,
        "max_box_overlap": 0.5,
        "critical_score": 0.85,
        "cooldown_s": 4.0,
    },
    "alerts": {
        "jsonl_dir": "/data/alerts",
        "max_in_memory": 500,
        "active_window_s": 3.0,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_env(cfg: dict, environ: dict[str, str] | None = None, prefix: str = "TIE__") -> dict:
    environ = dict(os.environ if environ is None else environ)
    out = copy.deepcopy(cfg)
    for name, raw in environ.items():
        if not name.startswith(prefix):
            continue
        path = [p.lower() for p in name[len(prefix):].split("__") if p]
        if not path:
            continue
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            try:
                node[path[-1]] = yaml.safe_load(raw)
            except yaml.YAMLError:
                node[path[-1]] = raw
    return out


def load_config(path: str | os.PathLike | None = None, environ: dict[str, str] | None = None) -> dict:
    path = path or os.environ.get("TIE_CONFIG", "/config/config.yaml")
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path)
    if p.is_file():
        with p.open("r", encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    return apply_env(cfg, environ)
