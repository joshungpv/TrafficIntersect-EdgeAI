import json

from tie.alerts import AlertManager
from tie.types import ConflictCandidate, TrackState


def _c(a, b, score=0.9):
    ta = TrackState(a, "car", 0.9, [0, 0, 1, 1], (0, 0), (1, 0), 0, 5, True)
    tb = TrackState(b, "bus", 0.9, [0, 0, 1, 1], (5, 0), (-1, 0), 0, 5, True)
    return ConflictCandidate(ta, tb, [0] * 12, 1.2, 0.5, (2.5, 0), score)


def test_jsonl_and_cooldown(tmp_path):
    am = AlertManager({"jsonl_dir": str(tmp_path)}, {"cooldown_s": 4.0, "critical_score": 0.85})
    t = 1_800_000_000.0
    assert len(am.process([_c(1, 2)], 1, t)) == 1
    assert am.process([_c(2, 1)], 2, t + 1) == []          # same pair, in cooldown
    new = am.process([_c(1, 2, 0.7), _c(3, 4, 0.7)], 3, t + 5)
    assert len(new) == 2 and all(a["level"] == "warning" for a in new)
    lines = (tmp_path / am.files()[0]).read_text().splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["track_ids"] == [1, 2] and first["level"] == "critical"
    assert am.recent(limit=1)[0]["frame_id"] == 3
