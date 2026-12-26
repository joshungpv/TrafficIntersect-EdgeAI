"""Generate a synthetic top-down intersection video with near-miss scenarios.

Used when no sample video is present, and by the tests. Cars are drawn as
solid rectangles so the motion detector picks them up without a model.

    python -m tie.synth /data/videos/sample.mp4 --seconds 30
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
ROAD = 160


def background() -> np.ndarray:
    img = np.full((H, W, 3), (70, 110, 70), np.uint8)
    cx, cy = W // 2, H // 2
    cv2.rectangle(img, (0, cy - ROAD // 2), (W, cy + ROAD // 2), (60, 60, 60), -1)
    cv2.rectangle(img, (cx - ROAD // 2, 0), (cx + ROAD // 2, H), (60, 60, 60), -1)
    for x in range(0, W, 40):
        if abs(x - cx) > ROAD // 2:
            cv2.line(img, (x, cy), (x + 20, cy), (200, 200, 200), 2)
    for y in range(0, H, 40):
        if abs(y - cy) > ROAD // 2:
            cv2.line(img, (cx, y), (cx, y + 20), (200, 200, 200), 2)
    for i in range(6):  # zebra crossings
        o = -ROAD // 2 + 10 + i * 25
        cv2.rectangle(img, (cx + o, cy - ROAD // 2 - 30), (cx + o + 12, cy - ROAD // 2 - 6), (220, 220, 220), -1)
        cv2.rectangle(img, (cx + o, cy + ROAD // 2 + 6), (cx + o + 12, cy + ROAD // 2 + 30), (220, 220, 220), -1)
    return img


# (start_s, axis, direction, lane_offset_px, speed_px_s, (w, h), color)
SCENARIOS = [
    (0.0, "x", +1, 40, 260, (70, 36), (40, 40, 220)),    # eastbound
    (0.6, "y", +1, -40, 230, (36, 70), (220, 120, 30)),  # southbound -> near miss with the first
    (4.0, "x", -1, -40, 300, (70, 36), (30, 200, 230)),
    (7.5, "y", -1, 40, 200, (36, 70), (200, 60, 200)),
    (6.0, "x", +1, 40, 220, (70, 36), (240, 240, 240)),   # second crossing conflict
    (12.0, "x", +1, 40, 280, (90, 40), (30, 30, 30)),
    (12.0, "x", -1, -40, 280, (70, 36), (60, 200, 60)),   # parallel, no conflict
    (16.0, "y", +1, -40, 260, (36, 70), (230, 230, 50)),
    (14.5, "x", -1, -40, 250, (70, 36), (230, 80, 80)),   # third conflict
]


def car_box(t: float, sc) -> tuple[int, int, int, int] | None:
    start, axis, d, lane, speed, (w, h), _ = sc
    dt = t - start
    if dt < 0:
        return None
    cx, cy = W / 2, H / 2
    if axis == "x":
        x = (-w if d > 0 else W + w) + d * speed * dt
        y = cy + lane
        if x < -w * 2 or x > W + w * 2:
            return None
    else:
        y = (-h if d > 0 else H + h) + d * speed * dt
        x = cx + lane
        if y < -h * 2 or y > H + h * 2:
            return None
    return int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)


def render(t: float, bg: np.ndarray, period: float = 20.0) -> np.ndarray:
    img = bg.copy()
    tt = math.fmod(t, period)
    for sc in SCENARIOS:
        b = car_box(tt, sc)
        if b is None:
            continue
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), sc[6], -1)
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (15, 15, 15), 2)
    cv2.putText(img, "TrafficIntersect-EdgeAI synthetic", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def generate(path: str | Path, seconds: float = 20.0, fps: int = 25) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write video to {path}")
    bg = background()
    for i in range(int(seconds * fps)):
        writer.write(render(i / fps, bg))
    writer.release()
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    print(generate(a.output, a.seconds, a.fps))


if __name__ == "__main__":
    main()
