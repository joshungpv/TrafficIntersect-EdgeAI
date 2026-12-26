import math

from tie.conflict import ConflictEngine, HeuristicScorer, pair_features
from tie.homography import Homography
from tie.tracker import GreedyTracker, iou
from tie.types import Detection, TrackState


def test_homography_calibrated_maps_points():
    h = Homography({"image_points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    "world_points": [[0, 10], [10, 10], [10, 0], [0, 0]]})
    assert h.calibrated
    x, y = h.project_one(50, 50)
    assert math.isclose(x, 5, abs_tol=1e-6) and math.isclose(y, 5, abs_tol=1e-6)


def test_homography_fallback_scale():
    h = Homography({"meters_per_pixel": 0.1})
    assert not h.calibrated
    assert h.project_one(100, 50) == (10.0, -5.0)


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_tracker_keeps_ids_and_estimates_velocity():
    tr = GreedyTracker({"min_hits": 2})
    for i in range(10):
        x = 10 * i
        dets = [Detection(x, 0, x + 40, 20, 0.9, 2, "car"), Detection(500, 300, 540, 320, 0.9, 0, "person")]
        grounds = [(x * 0.1, 0.0), (50.0, -30.0)]
        states = tr.update(dets, grounds, t=i * 0.1)
    ids = sorted(s.track_id for s in states)
    assert ids == [1, 2]
    car = next(s for s in states if s.cls_name == "car")
    assert car.confirmed
    assert math.isclose(car.velocity[0], 10.0, rel_tol=0.05)  # 1 m per 0.1 s


def _ts(tid, g, v):
    x = tid * 100
    return TrackState(tid, "car", 0.9, [x, 0, x + 50, 30], g, v, 0, 5, True)


def test_crossing_paths_score_high_parallel_low():
    scorer = HeuristicScorer({"ttc_threshold_s": 3.0, "min_distance_m": 2.5})
    engine = ConflictEngine({"threshold": 0.6}, scorer)
    a = _ts(1, (-10.0, 0.0), (10.0, 0.0))   # eastbound, at center in 1 s
    b = _ts(2, (0.0, 10.0), (0.0, -10.0))   # southbound, at center in 1 s
    hits = engine.evaluate([a, b])
    assert len(hits) == 1 and hits[0].ttc_s == 1.0 and hits[0].min_distance_m < 0.1
    c = _ts(3, (-10.0, 5.0), (10.0, 0.0))   # parallel lane, 5 m away
    assert engine.evaluate([a, c]) == []
    feats, *_ = pair_features(a, b, 4.0)
    assert len(feats) == 12


def test_rider_on_bicycle_is_not_a_conflict():
    engine = ConflictEngine({"threshold": 0.6}, HeuristicScorer({}))
    rider = TrackState(1, "person", 0.9, [100, 50, 140, 150], (0.0, 0.0), (3.0, 0.0), 0, 5, True)
    bike = TrackState(2, "bicycle", 0.9, [95, 90, 150, 155], (0.2, 0.0), (2.0, 0.5), 0, 5, True)
    assert engine.candidates([rider, bike]) == []


def test_rider_whose_upper_body_sticks_out_is_not_a_conflict():
    engine = ConflictEngine({"threshold": 0.6}, HeuristicScorer({}))
    rider = TrackState(1, "person", 0.9, [713, 27.7, 754.4, 89.1], (0.0, 0.0), (3.0, 0.0), 0, 5, True)
    bike = TrackState(2, "bicycle", 0.9, [689.9, 66.4, 765.6, 107.8], (0.2, 0.0), (2.0, 0.5), 0, 5, True)
    assert engine.candidates([rider, bike]) == []


def test_tracker_keeps_rider_and_bicycle_apart():
    tr = GreedyTracker({"min_hits": 1})
    for i in range(5):
        x = 100 + 5 * i
        dets = [Detection(x, 50, x + 40, 150, 0.9, 0, "person"), Detection(x - 5, 90, x + 50, 155, 0.9, 1, "bicycle")]
        states = tr.update(dets, [(x * 0.05, 0.0), (x * 0.05, -0.1)], t=i * 0.1)
    assert sorted(s.cls_name for s in states) == ["bicycle", "person"]
    assert len({s.track_id for s in states}) == 2
