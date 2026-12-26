"""Draw pipeline results on a frame (used by the CLI for annotated output)."""
from __future__ import annotations

import colorsys

import cv2
import numpy as np


def color_for(track_id: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(((track_id * 67) % 360) / 360.0, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_result(frame: np.ndarray, result: dict) -> np.ndarray:
    img = frame.copy()
    by_id = {}
    for t in result.get("tracks", []):
        by_id[t["id"]] = t
        x1, y1, x2, y2 = map(int, t["bbox"])
        c = color_for(t["id"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        label = f"#{t['id']} {t['cls']} {t['speed_mps'] * 3.6:.0f}km/h"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(img, label, (x1 + 3, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for cf in result.get("conflicts", []):
        a, b = by_id.get(cf["track_ids"][0]), by_id.get(cf["track_ids"][1])
        if not a or not b:
            continue
        pa = (int((a["bbox"][0] + a["bbox"][2]) / 2), int(a["bbox"][3]))
        pb = (int((b["bbox"][0] + b["bbox"][2]) / 2), int(b["bbox"][3]))
        cv2.line(img, pa, pb, (85, 45, 255), 3, cv2.LINE_AA)
        mid = ((pa[0] + pb[0]) // 2 + 6, (pa[1] + pb[1]) // 2)
        cv2.putText(img, f"TTC {cf['ttc_s']}s {cf['min_distance_m']}m", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (85, 45, 255), 2, cv2.LINE_AA)
    if result.get("alerts"):
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (60, 30, 210), -1)
        a = result["alerts"][0]
        cv2.putText(img, f"COLLISION RISK #{a['track_ids'][0]} - #{a['track_ids'][1]}  TTC {a['ttc_s']}s",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def draw_detections(frame: np.ndarray, dets: list) -> np.ndarray:
    img = frame.copy()
    for d in dets:
        c = color_for(abs(d.cls_id) + 1)
        cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), c, 2)
        cv2.putText(img, f"{d.cls_name} {d.score:.2f}", (int(d.x1), max(12, int(d.y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return img
