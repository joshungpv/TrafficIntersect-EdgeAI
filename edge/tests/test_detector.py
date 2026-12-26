import numpy as np
import pytest

from tie.detector import MotionDetector, letterbox, parse_names, postprocess_yolo


def test_letterbox_shape_and_scale():
    img = np.zeros((360, 640, 3), np.uint8)
    out, r, (left, top) = letterbox(img, 320)
    assert out.shape == (320, 320, 3) and r == 0.5 and left == 0 and top == 70


def test_postprocess_end2end():
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [10, 10, 50, 50, 0.9, 2]
    out[0, 1] = [0, 0, 5, 5, 0.1, 0]
    rows = postprocess_yolo(out, 0.35, 0.5)
    assert rows.shape == (1, 6) and rows[0, 5] == 2


@pytest.mark.parametrize("transpose", [False, True])
def test_postprocess_classic_with_nms(transpose):
    nc, anchors = 3, 100
    out = np.zeros((4 + nc, anchors), np.float32)
    out[:4, 0] = [100, 100, 40, 40]; out[4 + 2, 0] = 0.9
    out[:4, 1] = [102, 101, 40, 40]; out[4 + 2, 1] = 0.8   # duplicate of 0
    out[:4, 2] = [300, 300, 20, 20]; out[4 + 0, 2] = 0.7
    if transpose:
        out = out.T
    rows = postprocess_yolo(out[None], 0.35, 0.5)
    assert len(rows) == 2
    assert sorted(rows[:, 5].tolist()) == [0.0, 2.0]
    np.testing.assert_allclose(rows[0, :4], [80, 80, 120, 120])


def test_parse_names_from_ultralytics_metadata():
    assert parse_names({"names": "{0: 'car', 1: 'bus'}"}) == ["car", "bus"]
    assert parse_names({}) == []


def test_motion_detector_finds_moving_box():
    det = MotionDetector({"motion": {"min_area": 100, "scale": 1.0}})
    found = []
    for i in range(40):
        img = np.full((240, 320, 3), 80, np.uint8)
        x = 10 + i * 5
        img[100:140, x:x + 40] = 230
        found = det.detect(img)
    assert len(found) == 1
    d = found[0]
    assert abs((d.x1 + d.x2) / 2 - (10 + 39 * 5 + 20)) < 15
