from tie.config import DEFAULTS, apply_env


def test_env_override_parses_yaml_values():
    cfg = apply_env(DEFAULTS, {"TIE__DETECTOR__BACKEND": "onnx", "TIE__PIPELINE__PROCESS_FPS": "10",
                               "TIE__DETECTOR__KEEP_CLASSES": "[car, bus]", "OTHER": "x"})
    assert cfg["detector"]["backend"] == "onnx"
    assert cfg["pipeline"]["process_fps"] == 10
    assert cfg["detector"]["keep_classes"] == ["car", "bus"]
    assert DEFAULTS["detector"]["backend"] == "auto"  # defaults untouched
