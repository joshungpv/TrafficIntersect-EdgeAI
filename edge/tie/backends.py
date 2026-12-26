"""Inference backend abstraction.

Two runtimes are supported behind one small interface:

* ``onnx``  - ONNX Runtime on CPU (dev machines, CI, any x86/ARM box).
* ``qnn``   - ONNX Runtime with the Qualcomm QNN Execution Provider, which runs
  the model on the Hexagon NPU (HTP). It accepts a QDQ-quantized ``.onnx``
  (e.g. W8A16 from Qualcomm AI Hub) or an AI Hub "precompiled QNN ONNX"
  (an ``.onnx`` with an EPContext node next to its ``.bin`` context binary).

Both return a :class:`Session` that exposes ``run(inputs) -> list[np.ndarray]``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("tie.backends")


class BackendUnavailable(RuntimeError):
    pass


def ort_available_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover
        return []
    return list(ort.get_available_providers())


def qnn_available() -> bool:
    return "QNNExecutionProvider" in ort_available_providers()


class Session:
    """Thin wrapper over an ONNX Runtime session."""

    def __init__(self, model_path: str, backend: str, qnn_cfg: dict | None = None, threads: int = 0):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"model not found: {model_path}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads

        if backend == "qnn":
            if not qnn_available():
                raise BackendUnavailable(
                    "QNNExecutionProvider is not available in this onnxruntime build. "
                    "Install an onnxruntime build with QNN support (see README, 'Chạy trên thiết bị')."
                )
            qnn_cfg = qnn_cfg or {}
            provider_opts = {
                "backend_path": str(qnn_cfg.get("backend_path", "libQnnHtp.so")),
                "htp_performance_mode": str(qnn_cfg.get("htp_performance_mode", "burst")),
            }
            provider_opts.update({k: str(v) for k, v in (qnn_cfg.get("extra_options") or {}).items()})
            # Set qnn.disable_cpu_fallback: true to fail loudly when a node
            # cannot run on the NPU instead of quietly running it on CPU.
            if qnn_cfg.get("disable_cpu_fallback"):
                opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            providers = [("QNNExecutionProvider", provider_opts), "CPUExecutionProvider"]
        elif backend == "onnx":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"unknown backend: {backend}")

        self.backend = backend
        self.model_path = str(path)
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.providers = self.sess.get_providers()
        self.inputs = self.sess.get_inputs()
        self.outputs = self.sess.get_outputs()
        self.metadata = dict(self.sess.get_modelmeta().custom_metadata_map or {})
        log.info("loaded %s with %s (providers=%s)", path.name, backend, self.providers)

    @property
    def input_name(self) -> str:
        return self.inputs[0].name

    @property
    def input_shape(self) -> list:
        return list(self.inputs[0].shape)

    @property
    def input_dtype(self) -> np.dtype:
        t = self.inputs[0].type
        return {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(uint8)": np.uint8,
            "tensor(int8)": np.int8,
            "tensor(uint16)": np.uint16,
        }.get(t, np.float32)

    def run(self, inputs: dict[str, np.ndarray] | np.ndarray) -> list[np.ndarray]:
        if isinstance(inputs, np.ndarray):
            inputs = {self.input_name: inputs}
        return self.sess.run(None, inputs)

    def info(self) -> dict:
        return {
            "backend": self.backend,
            "model_path": self.model_path,
            "providers": self.providers,
            "input": {"name": self.input_name, "shape": self.input_shape, "type": self.inputs[0].type},
            "outputs": [{"name": o.name, "shape": list(o.shape)} for o in self.outputs],
        }


def resolve_backend(requested: str, model_path: str, fallback: str) -> str:
    """Pick a concrete backend for ``auto``.

    ``auto`` -> ``qnn`` if the model exists and the QNN EP is present,
    ``onnx`` if the model exists, otherwise ``fallback`` (no model needed).
    """
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if model_path and Path(model_path).is_file():
        return "qnn" if qnn_available() else "onnx"
    return fallback
