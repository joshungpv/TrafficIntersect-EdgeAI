"""Image -> ground-plane (meters) projection."""
from __future__ import annotations

import cv2
import numpy as np


class Homography:
    def __init__(self, cfg: dict):
        img = np.asarray(cfg.get("image_points") or [], dtype=np.float64)
        world = np.asarray(cfg.get("world_points") or [], dtype=np.float64)
        self.calibrated = False
        if len(img) >= 4 and len(img) == len(world):
            H, _ = cv2.findHomography(img, world, method=0)
            if H is None:
                raise ValueError("homography: points are degenerate")
            self.H = H
            self.calibrated = True
        else:
            s = float(cfg.get("meters_per_pixel", 0.05))
            # y grows downward in the image; flip so +y points "up the road"
            self.H = np.array([[s, 0, 0], [0, -s, 0], [0, 0, 1]], dtype=np.float64)
        self.scale_hint = float(cfg.get("meters_per_pixel", 0.05))

    def project(self, points: np.ndarray | list) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def project_one(self, u: float, v: float) -> tuple[float, float]:
        x, y = self.project([[u, v]])[0]
        return float(x), float(y)

    def info(self) -> dict:
        return {"calibrated": self.calibrated, "H": np.round(self.H, 6).tolist()}
