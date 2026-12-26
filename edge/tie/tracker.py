"""GreedyTracker: frame-to-frame association by IoU, with a ground-distance gate.

Velocities are estimated on the ground plane (m/s) with a least-squares fit
over the last ``velocity_window`` positions, which is what ConflictNet needs.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .types import Detection, TrackState


# Detections only join a track of the same kind of road user. YOLO may flip
# car/truck/bus between frames, but a rider and their bicycle must stay apart.
CLASS_GROUPS = {
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "van": "vehicle",
    "bicycle": "two_wheeler", "motorcycle": "two_wheeler", "motorbike": "two_wheeler", "scooter": "two_wheeler",
    "person": "person", "pedestrian": "person",
}


def class_group(name: str) -> str:
    return CLASS_GROUPS.get(name, name)


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class _Track:
    def __init__(self, tid: int, det: Detection, ground: tuple[float, float], t: float, history: int):
        self.id = tid
        self.bbox = det.bbox
        self.score = det.score
        self.classes: Counter[str] = Counter({det.cls_name: 1})
        self.hist: deque[tuple[float, float, float]] = deque(maxlen=history)
        self.hist.append((t, ground[0], ground[1]))
        self.hits = 1
        self.age = 0  # frames since last match
        self.velocity = (0.0, 0.0)

    @property
    def ground(self) -> tuple[float, float]:
        _, x, y = self.hist[-1]
        return x, y

    def predicted_ground(self, t: float) -> tuple[float, float]:
        tl, x, y = self.hist[-1]
        dt = max(0.0, t - tl)
        return x + self.velocity[0] * dt, y + self.velocity[1] * dt

    def update(self, det: Detection, ground: tuple[float, float], t: float, window: int):
        self.bbox = det.bbox
        self.score = det.score
        self.classes[det.cls_name] += 1
        self.hist.append((t, ground[0], ground[1]))
        self.hits += 1
        self.age = 0
        pts = list(self.hist)[-window:]
        if len(pts) >= 2:
            arr = np.asarray(pts)
            ts = arr[:, 0] - arr[0, 0]
            if ts[-1] > 1e-6:
                vx = np.polyfit(ts, arr[:, 1], 1)[0]
                vy = np.polyfit(ts, arr[:, 2], 1)[0]
                self.velocity = (float(vx), float(vy))


class GreedyTracker:
    def __init__(self, cfg: dict):
        self.iou_threshold = float(cfg.get("iou_threshold", 0.25))
        self.max_dist = float(cfg.get("max_center_distance_m", 4.0))
        self.max_age = int(cfg.get("max_age", 15))
        self.min_hits = int(cfg.get("min_hits", 3))
        self.history = int(cfg.get("history", 30))
        self.window = int(cfg.get("velocity_window", 8))
        self.tracks: list[_Track] = []
        self._next_id = 1

    def reset(self):
        self.tracks.clear()
        self._next_id = 1

    def update(self, dets: list[Detection], grounds: list[tuple[float, float]], t: float) -> list[TrackState]:
        pairs = []
        for ti, tr in enumerate(self.tracks):
            pg = tr.predicted_ground(t)
            tr_group = class_group(tr.classes.most_common(1)[0][0])
            for di, det in enumerate(dets):
                if class_group(det.cls_name) != tr_group:
                    continue
                ov = iou(tr.bbox, det.bbox)
                g = grounds[di]
                dist = ((pg[0] - g[0]) ** 2 + (pg[1] - g[1]) ** 2) ** 0.5
                if ov >= self.iou_threshold:
                    pairs.append((ov + 1.0, ti, di))  # IoU matches rank first
                elif dist <= self.max_dist:
                    pairs.append((1.0 - dist / self.max_dist, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(dets[di], grounds[di], t, self.window)

        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.age += 1
        for di, det in enumerate(dets):
            if di not in used_d:
                self.tracks.append(_Track(self._next_id, det, grounds[di], t, self.history))
                self._next_id += 1
        self.tracks = [tr for tr in self.tracks if tr.age <= self.max_age]

        states = []
        for tr in self.tracks:
            if tr.age > 0:
                continue  # only report tracks seen in this frame
            states.append(
                TrackState(
                    track_id=tr.id,
                    cls_name=tr.classes.most_common(1)[0][0],
                    score=tr.score,
                    bbox=list(tr.bbox),
                    ground=tr.ground,
                    velocity=tr.velocity,
                    age=tr.age,
                    hits=tr.hits,
                    confirmed=tr.hits >= self.min_hits,
                )
            )
        return states
