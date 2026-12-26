"""ConflictNet: score the collision risk of each pair of tracks.

Feature contract (one row per candidate pair, float32, order matters). Train
your ConflictNet on exactly these columns, computed in the ground plane:

    0  dx            b.x - a.x                      (m)
    1  dy            b.y - a.y                      (m)
    2  dvx           b.vx - a.vx                    (m/s)
    3  dvy           b.vy - a.vy                    (m/s)
    4  distance      |p|                            (m)
    5  closing_speed -(p . v) / |p|  (> 0 = closing) (m/s)
    6  t_cpa         time to closest approach, clipped to [0, horizon] (s)
    7  d_cpa         distance at closest approach   (m)
    8  speed_a       |v_a|                          (m/s)
    9  speed_b       |v_b|                          (m/s)
   10  cos_heading   cos(angle between v_a and v_b)
   11  sin_heading   |sin(angle between v_a and v_b)|

Model I/O: input ``[N, 12]`` float32. Output ``[N]`` or ``[N, 1]`` probability
(or logit, auto-detected when values fall outside [0, 1]) or ``[N, 2]`` logits
where column 1 is "conflict". Models with a fixed batch dimension (common
after NPU compilation, e.g. ``[1, 12]``) are run row by row.
"""
from __future__ import annotations

import itertools
import logging
import math
import threading

import numpy as np

from .backends import Session, resolve_backend
from .types import ConflictCandidate, TrackState

log = logging.getLogger("tie.conflict")

FEATURE_NAMES = [
    "dx", "dy", "dvx", "dvy", "distance", "closing_speed",
    "t_cpa", "d_cpa", "speed_a", "speed_b", "cos_heading", "sin_heading",
]
NUM_FEATURES = len(FEATURE_NAMES)


def pair_features(a: TrackState, b: TrackState, horizon: float) -> tuple[list[float], float, float, tuple[float, float]]:
    px, py = b.ground[0] - a.ground[0], b.ground[1] - a.ground[1]
    vx, vy = b.velocity[0] - a.velocity[0], b.velocity[1] - a.velocity[1]
    dist = math.hypot(px, py)
    v2 = vx * vx + vy * vy
    closing = -(px * vx + py * vy) / dist if dist > 1e-6 else 0.0
    t_cpa = -(px * vx + py * vy) / v2 if v2 > 1e-9 else 0.0
    t_cpa = float(min(max(t_cpa, 0.0), horizon))
    d_cpa = math.hypot(px + vx * t_cpa, py + vy * t_cpa)
    sa, sb = a.speed, b.speed
    if sa > 1e-6 and sb > 1e-6:
        cos_h = (a.velocity[0] * b.velocity[0] + a.velocity[1] * b.velocity[1]) / (sa * sb)
        cos_h = max(-1.0, min(1.0, cos_h))
    else:
        cos_h = 1.0
    sin_h = math.sqrt(max(0.0, 1.0 - cos_h * cos_h))
    meet = (
        (a.ground[0] + a.velocity[0] * t_cpa + b.ground[0] + b.velocity[0] * t_cpa) / 2,
        (a.ground[1] + a.velocity[1] * t_cpa + b.ground[1] + b.velocity[1] * t_cpa) / 2,
    )
    feats = [px, py, vx, vy, dist, closing, t_cpa, d_cpa, sa, sb, cos_h, sin_h]
    return feats, t_cpa, d_cpa, meet


def box_overlap(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box (1.0 = one box inside the other)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / small if small > 0 else 0.0


TWO_WHEELERS = {"bicycle", "motorcycle", "motorbike", "scooter"}


def is_rider(a: TrackState, b: TrackState) -> bool:
    """True when one track is a person sitting on the other (a two-wheeler)."""
    if a.cls_name == "person" and b.cls_name in TWO_WHEELERS:
        p, v = a.bbox, b.bbox
    elif b.cls_name == "person" and a.cls_name in TWO_WHEELERS:
        p, v = b.bbox, a.bbox
    else:
        return False
    pw = max(p[2] - p[0], 1e-6)
    x_overlap = max(0.0, min(p[2], v[2]) - max(p[0], v[0])) / pw
    feet_on_vehicle = v[1] <= p[3] <= v[3] + 0.15 * (v[3] - v[1])
    return x_overlap >= 0.6 and feet_on_vehicle


class BaseScorer:
    name = "base"

    def score(self, feats: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict:
        return {"backend": self.name}


class HeuristicScorer(BaseScorer):
    """Physics fallback (closest point of approach) used until ConflictNet is trained."""

    name = "heuristic"

    def __init__(self, cfg: dict):
        self.ttc = float(cfg.get("ttc_threshold_s", 3.0))
        self.dmin = float(cfg.get("min_distance_m", 2.5))

    def score(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros((0,), dtype=np.float32)
        closing = feats[:, 5]
        t_cpa = feats[:, 6]
        d_cpa = feats[:, 7]
        s_dist = np.exp(-((d_cpa / self.dmin) ** 2))
        s_time = np.clip(1.0 - t_cpa / (self.ttc * 1.5), 0.0, 1.0)
        s = s_dist * (0.4 + 0.6 * s_time)
        s = np.where(closing > 0.0, s, s * 0.2)
        return s.astype(np.float32)

    def info(self) -> dict:
        return {"backend": "heuristic", "model_path": None, "ttc_threshold_s": self.ttc, "min_distance_m": self.dmin}


class OnnxScorer(BaseScorer):
    def __init__(self, cfg: dict, backend: str, qnn_cfg: dict | None = None):
        self.name = backend
        self.session = Session(cfg["model_path"], backend, qnn_cfg)
        shape = self.session.input_shape
        self.fixed_batch = isinstance(shape[0], int) and shape[0] > 0 if shape else False
        self.batch = int(shape[0]) if self.fixed_batch else 0
        feat_dim = shape[-1] if shape else None
        if isinstance(feat_dim, int) and feat_dim != NUM_FEATURES:
            raise ValueError(f"ConflictNet expects {NUM_FEATURES} features, model input is {shape}")
        self._lock = threading.Lock()

    def _run(self, x: np.ndarray) -> np.ndarray:
        with self._lock:
            out = np.asarray(self.session.run(x.astype(self.session.input_dtype))[0], dtype=np.float32)
        if out.ndim == 2 and out.shape[1] == 2:
            e = np.exp(out - out.max(axis=1, keepdims=True))
            return e[:, 1] / e.sum(axis=1)
        out = out.reshape(len(x), -1)[:, 0]
        if out.min(initial=0.0) < 0.0 or out.max(initial=0.0) > 1.0:
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def score(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros((0,), dtype=np.float32)
        if not self.fixed_batch:
            return self._run(feats)
        res = []
        for i in range(0, len(feats), self.batch):
            chunk = feats[i : i + self.batch]
            n = len(chunk)
            if n < self.batch:
                chunk = np.concatenate([chunk, np.zeros((self.batch - n, NUM_FEATURES), np.float32)])
            res.append(self._run(chunk)[:n])
        return np.concatenate(res)

    def info(self) -> dict:
        return self.session.info()


def build_scorer(cfg: dict, qnn_cfg: dict | None = None) -> BaseScorer:
    backend = resolve_backend(cfg.get("backend", "auto"), cfg.get("model_path", ""), fallback="heuristic")
    if backend == "heuristic":
        return HeuristicScorer(cfg)
    if backend in ("onnx", "qnn"):
        return OnnxScorer(cfg, backend, qnn_cfg)
    raise ValueError(f"unknown conflict backend: {backend}")


class ConflictEngine:
    """Builds candidate pairs, scores them and filters them into conflicts."""

    def __init__(self, cfg: dict, scorer: BaseScorer):
        self.scorer = scorer
        self.horizon = float(cfg.get("horizon_s", 4.0))
        self.threshold = float(cfg.get("threshold", 0.6))
        self.min_speed = float(cfg.get("min_speed_mps", 0.8))
        self.ttc_threshold = float(cfg.get("ttc_threshold_s", 3.0))
        # A rider and their bicycle/motorbike (or a double detection) overlap
        # heavily in the image; such pairs are one road user, not a conflict.
        self.max_box_overlap = float(cfg.get("max_box_overlap", 0.5))

    def candidates(self, tracks: list[TrackState]) -> list[ConflictCandidate]:
        live = [t for t in tracks if t.confirmed]
        out = []
        for a, b in itertools.combinations(live, 2):
            if a.speed < self.min_speed and b.speed < self.min_speed:
                continue
            if box_overlap(a.bbox, b.bbox) > self.max_box_overlap or is_rider(a, b):
                continue
            feats, t_cpa, d_cpa, meet = pair_features(a, b, self.horizon)
            out.append(ConflictCandidate(a, b, feats, t_cpa, d_cpa, meet))
        return out

    def evaluate(self, tracks: list[TrackState]) -> list[ConflictCandidate]:
        cands = self.candidates(tracks)
        if not cands:
            return []
        x = np.asarray([c.features for c in cands], dtype=np.float32)
        scores = self.scorer.score(x)
        hits = []
        for c, s in zip(cands, scores):
            c.score = float(s)
            if c.score >= self.threshold:
                hits.append(c)
        return hits
