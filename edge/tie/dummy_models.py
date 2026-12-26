"""Build small ONNX models for testing the ONNX/QNN path without trained weights.

    python -m tie.dummy_models conflictnet /models/conflictnet.onnx

* ``conflictnet``: logistic regression on the 12 pair features (closest
  approach distance and time). Same input/output contract as a real ConflictNet.
* ``yolo_e2e``: returns fixed boxes in YOLO26 end-to-end layout ``[1, 300, 6]``.

Needs the ``onnx`` package (in requirements-dev.txt and in the Docker image).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .conflict import FEATURE_NAMES, NUM_FEATURES


def _save(model, path: str | Path) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def make_conflictnet_onnx(path: str | Path, fixed_batch: int | None = None) -> Path:
    from onnx import TensorProto, helper, numpy_helper

    w = np.zeros((NUM_FEATURES, 1), np.float32)
    w[FEATURE_NAMES.index("d_cpa")] = -2.2
    w[FEATURE_NAMES.index("t_cpa")] = -0.9
    w[FEATURE_NAMES.index("closing_speed")] = 0.25
    b = np.array([3.2], np.float32)
    batch = fixed_batch if fixed_batch else "N"
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["features", "W"], ["z0"]),
            helper.make_node("Add", ["z0", "B"], ["z"]),
            helper.make_node("Sigmoid", ["z"], ["conflict_prob"]),
        ],
        "conflictnet_dummy",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [batch, NUM_FEATURES])],
        [helper.make_tensor_value_info("conflict_prob", TensorProto.FLOAT, [batch, 1])],
        initializer=[numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="tie-dummy")
    model.ir_version = 8
    return _save(model, path)


def make_yolo_e2e_onnx(path: str | Path, size: int = 640, boxes: list[list[float]] | None = None) -> Path:
    from onnx import TensorProto, helper, numpy_helper

    out = np.zeros((1, 300, 6), np.float32)
    for i, row in enumerate(boxes or [[100, 100, 200, 180, 0.9, 2], [300, 300, 340, 400, 0.8, 0]]):
        out[0, i] = row
    graph = helper.make_graph(
        [
            # depend on the input so the graph is valid, then add the constant boxes
            helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
            helper.make_node("Mul", ["s", "zero"], ["s0"]),
            helper.make_node("Add", ["boxes", "s0"], ["output0"]),
        ],
        "yolo_e2e_dummy",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 300, 6])],
        initializer=[numpy_helper.from_array(out, "boxes"), numpy_helper.from_array(np.array(0, np.float32), "zero")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="tie-dummy")
    model.ir_version = 8
    model.metadata_props.add(key="names", value="{0: 'person', 1: 'bicycle', 2: 'car'}")
    return _save(model, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["conflictnet", "yolo_e2e"])
    ap.add_argument("output")
    ap.add_argument("--fixed-batch", type=int, default=None, help="conflictnet only, e.g. 1 for NPU-style models")
    a = ap.parse_args()
    if a.kind == "conflictnet":
        print(make_conflictnet_onnx(a.output, a.fixed_batch))
    else:
        print(make_yolo_e2e_onnx(a.output))


if __name__ == "__main__":
    main()
