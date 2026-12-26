import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tie.config import DEFAULTS, deep_merge  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return deep_merge(
        DEFAULTS,
        {
            "source": {"uri": str(tmp_path / "videos" / "synth.mp4"), "realtime": False, "loop": False},
            "pipeline": {"process_fps": 500, "send_frames": True, "preview_max_width": 320},
            "models": {"dir": str(tmp_path / "models"), "watch": False},
            "detector": {"backend": "auto", "model_path": str(tmp_path / "models" / "yolo.onnx")},
            "conflict": {"backend": "auto", "model_path": str(tmp_path / "models" / "conflictnet.onnx")},
            "alerts": {"jsonl_dir": str(tmp_path / "alerts")},
        },
    )
