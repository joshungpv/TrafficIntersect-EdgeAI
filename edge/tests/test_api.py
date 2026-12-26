import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tie.main import create_app


@pytest.fixture
def client(cfg):
    app = create_app(cfg, start_pipeline=True)
    with TestClient(app) as c:
        yield c


def _wait(pred, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(0.2)
    return False


def test_health_config_models(client):
    assert _wait(lambda: client.get("/api/health").json()["source"]["status"] in ("running", "ended"))
    h = client.get("/api/health").json()
    assert h["models"] == {"detector": "motion", "conflict": "heuristic"}
    assert client.get("/api/config").json()["detector"]["backend"] == "auto"
    r = client.patch("/api/config", json={"section": "conflict", "values": {"threshold": 0.5}})
    assert r.status_code == 200 and r.json()["threshold"] == 0.5
    assert client.patch("/api/config", json={"section": "source", "values": {"uri": "x"}}).status_code == 400


def test_full_run_produces_alerts_and_ws_stream(client, cfg):
    with client.websocket_connect("/ws/infer") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        msg = ws.receive_json()
        assert msg["type"] == "result" and msg["jpeg"]
    # synthetic video has 3 designed near misses; the first comes within ~3 s
    assert _wait(lambda: client.get("/api/alerts").json()["total"] >= 1, timeout=120)
    alerts = client.get("/api/alerts").json()["alerts"]
    assert alerts[0]["type"] == "collision_risk" and len(alerts[0]["track_ids"]) == 2
    files = client.get("/api/alerts/files").json()["files"]
    assert files and client.get(f"/api/alerts/files/{files[0]}").status_code == 200


def test_infer_and_push_mode(client):
    img = np.full((240, 320, 3), 90, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    r = client.post("/api/infer", files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200 and "detections" in r.json()
    assert client.post("/api/infer", files={"file": ("f.jpg", b"junk", "image/jpeg")}).status_code == 400
    with client.websocket_connect("/ws/infer?mode=push") as ws:
        for _ in range(3):
            ws.send_bytes(buf.tobytes())
            res = ws.receive_json()
            assert res["type"] == "result" and res["image_size"] == [320, 240]


def test_model_reload_switches_to_onnx(client, cfg):
    pytest.importorskip("onnx")
    from tie.dummy_models import make_conflictnet_onnx

    make_conflictnet_onnx(cfg["conflict"]["model_path"])
    r = client.post("/api/models/reload")
    assert r.status_code == 200
    assert r.json()["conflict"]["backend"] in ("onnx", "qnn")


def test_switch_source_keeps_processing(client, cfg, tmp_path):
    from tie.synth import generate

    assert _wait(lambda: client.get("/api/stats").json()["frames_processed"] > 5)
    other = generate(tmp_path / "other.mp4", seconds=4)
    r = client.post("/api/source", json={"type": "file", "uri": str(other)})
    assert r.status_code == 200
    before = client.get("/api/stats").json()["frames_processed"]
    assert _wait(lambda: client.get("/api/stats").json()["frames_processed"] > before + 5, timeout=30)
    assert client.get("/api/source").json()["uri"] == str(other)
