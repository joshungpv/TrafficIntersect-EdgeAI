"""Alerts: build, de-duplicate (per-pair cooldown), keep in memory, append to JSONL."""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .types import ConflictCandidate


class AlertManager:
    def __init__(self, cfg: dict, conflict_cfg: dict):
        self.dir = Path(cfg.get("jsonl_dir", "/data/alerts"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buffer: deque[dict] = deque(maxlen=int(cfg.get("max_in_memory", 500)))
        self.active_window = float(cfg.get("active_window_s", 3.0))
        self.cooldown = float(conflict_cfg.get("cooldown_s", 4.0))
        self.critical = float(conflict_cfg.get("critical_score", 0.85))
        self._last_pair: dict[tuple[int, int], float] = {}
        self._lock = threading.Lock()
        self.total = 0

    def path_for(self, ts: float) -> Path:
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%d")
        return self.dir / f"alerts-{day}.jsonl"

    def process(self, conflicts: list[ConflictCandidate], frame_id: int, ts: float, source: str = "") -> list[dict]:
        new = []
        for c in conflicts:
            key = tuple(sorted((c.a.track_id, c.b.track_id)))
            last = self._last_pair.get(key)
            if last is not None and ts - last < self.cooldown:
                continue
            self._last_pair[key] = ts
            alert = {
                "id": uuid.uuid4().hex[:12],
                "ts": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds"),
                "epoch": round(ts, 3),
                "frame_id": frame_id,
                "source": source,
                "type": "collision_risk",
                "level": "critical" if c.score >= self.critical else "warning",
                "score": round(c.score, 3),
                "ttc_s": round(c.ttc_s, 2),
                "min_distance_m": round(c.min_distance_m, 2),
                "meeting_point": [round(c.meeting_point[0], 2), round(c.meeting_point[1], 2)],
                "track_ids": list(key),
                "objects": [c.a.to_dict(), c.b.to_dict()],
            }
            new.append(alert)
        if new:
            self._write(new, ts)
        # forget old pairs
        cutoff = ts - max(self.cooldown * 4, 30.0)
        self._last_pair = {k: v for k, v in self._last_pair.items() if v >= cutoff}
        return new

    def _write(self, alerts: list[dict], ts: float):
        with self._lock:
            with self.path_for(ts).open("a", encoding="utf-8") as fh:
                for a in alerts:
                    fh.write(json.dumps(a, ensure_ascii=False) + "\n")
            self.buffer.extend(alerts)
            self.total += len(alerts)

    def recent(self, limit: int = 100, since: float | None = None, level: str | None = None) -> list[dict]:
        with self._lock:
            items = list(self.buffer)
        if since is not None:
            items = [a for a in items if a["epoch"] > since]
        if level:
            items = [a for a in items if a["level"] == level]
        return list(reversed(items))[:limit]

    def active(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        with self._lock:
            return [a for a in self.buffer if now - a["epoch"] <= self.active_window]

    def files(self) -> list[str]:
        return sorted(p.name for p in self.dir.glob("alerts-*.jsonl"))
