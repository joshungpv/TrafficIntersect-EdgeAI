from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls_id: int
    cls_name: str

    @property
    def bbox(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)


@dataclass
class TrackState:
    track_id: int
    cls_name: str
    score: float
    bbox: list[float]
    ground: tuple[float, float]
    velocity: tuple[float, float]
    age: int
    hits: int
    confirmed: bool

    @property
    def speed(self) -> float:
        return (self.velocity[0] ** 2 + self.velocity[1] ** 2) ** 0.5

    def to_dict(self) -> dict:
        return {
            "id": self.track_id,
            "cls": self.cls_name,
            "score": round(self.score, 3),
            "bbox": [round(v, 1) for v in self.bbox],
            "ground": [round(self.ground[0], 2), round(self.ground[1], 2)],
            "velocity": [round(self.velocity[0], 2), round(self.velocity[1], 2)],
            "speed_mps": round(self.speed, 2),
            "confirmed": self.confirmed,
        }


@dataclass
class ConflictCandidate:
    a: TrackState
    b: TrackState
    features: list[float]
    ttc_s: float
    min_distance_m: float
    meeting_point: tuple[float, float]
    score: float = 0.0
    extra: dict = field(default_factory=dict)
