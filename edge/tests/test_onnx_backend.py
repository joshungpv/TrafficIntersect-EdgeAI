import numpy as np
import pytest

pytest.importorskip("onnx")

from tie.backends import resolve_backend  # noqa: E402
from tie.conflict import NUM_FEATURES, OnnxScorer, build_scorer  # noqa: E402
from tie.detector import YoloDetector, build_detector  # noqa: E402
from tie.dummy_models import make_conflictnet_onnx, make_yolo_e2e_onnx  # noqa: E402


def test_resolve_backend_auto(tmp_path):
    assert resolve_backend("auto", str(tmp_path / "missing.onnx"), "motion") == "motion"
    p = make_conflictnet_onnx(tmp_path / "c.onnx")
    assert resolve_backend("auto", str(p), "heuristic") in ("onnx", "qnn")
    assert resolve_backend("onnx", "", "motion") == "onnx"


@pytest.mark.parametrize("fixed_batch", [None, 1])
def test_conflictnet_onnx_scores(tmp_path, fixed_batch):
    p = make_conflictnet_onnx(tmp_path / "c.onnx", fixed_batch)
    scorer = build_scorer({"backend": "onnx", "model_path": str(p)})
    assert isinstance(scorer, OnnxScorer)
    x = np.zeros((3, NUM_FEATURES), np.float32)
    x[0, 7], x[0, 6] = 0.2, 1.0    # near miss
    x[1, 7], x[1, 6] = 10.0, 1.0   # far apart
    s = scorer.score(x)
    assert s.shape == (3,)
    assert s[0] > 0.6 > s[1]


def test_yolo_detector_maps_boxes_back(tmp_path):
    p = make_yolo_e2e_onnx(tmp_path / "y.onnx", size=640)
    det = build_detector({"backend": "onnx", "model_path": str(p), "keep_classes": ["car", "person"]})
    assert isinstance(det, YoloDetector) and det.class_names[:3] == ["person", "bicycle", "car"]
    frame = np.zeros((360, 640, 3), np.uint8)  # letterbox: r=1, top pad 140
    dets = det.detect(frame)
    assert [d.cls_name for d in dets] == ["car", "person"]
    np.testing.assert_allclose(dets[0].bbox, [100, 0, 200, 40], atol=1e-3)  # y clipped at 0


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_detector({"backend": "onnx", "model_path": str(tmp_path / "nope.onnx")})
