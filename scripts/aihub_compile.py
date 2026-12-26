#!/usr/bin/env python3
"""Quantize (W8A16) and compile a model for the Qualcomm NPU with Qualcomm AI Hub.

TEMPLATE, not tested here: it needs a Qualcomm AI Hub account and token
(`pip install qai-hub && qai-hub configure --api_token <token>`).

    python scripts/aihub_compile.py models/yolo26n.onnx --calib data/calib --device "<AI Hub device name>"

Output: a QDQ ONNX (W8A16) that ONNX Runtime's QNN Execution Provider runs on the HTP,
which is what `detector.backend: qnn` loads. Use `--target precompiled_qnn_onnx` for an
ONNX + context binary pair (faster load). Run `qai-hub list-devices` for device names.

About QNN DLC: AI Hub can also produce a .dlc (`--target qnn_dlc`). This project loads models
through ONNX Runtime, so prefer the ONNX targets; a DLC needs the QAIRT runtime instead
(see README, "Về định dạng DLC").
"""
import argparse
from pathlib import Path

import numpy as np


def load_calibration(folder: Path, size: int, limit: int) -> list[np.ndarray]:
    import cv2

    images = sorted([p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])[:limit]
    if not images:
        raise SystemExit(f"no calibration images in {folder}")
    out = []
    for p in images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        r = min(size / h, size / w)
        img = cv2.resize(img, (int(w * r), int(h * r)))
        canvas = np.full((size, size, 3), 114, np.uint8)
        top, left = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
        canvas[top : top + img.shape[0], left : left + img.shape[1]] = img
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--calib", required=True, help="folder of ~100-500 images from your cameras (FLUID frames work)")
    ap.add_argument("--device", required=True, help='AI Hub device name, see `qai-hub list-devices`')
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--target", default="onnx", choices=["onnx", "precompiled_qnn_onnx", "qnn_dlc", "qnn_context_binary"])
    ap.add_argument("--out", default="models/")
    a = ap.parse_args()

    import qai_hub as hub

    device = hub.Device(a.device)
    input_name = "images"
    calib = {input_name: load_calibration(Path(a.calib), a.size, a.limit)}
    print(f"quantizing with {len(calib[input_name])} calibration images (weights int8, activations int16)")
    qjob = hub.submit_quantize_job(
        model=a.onnx,
        calibration_data=calib,
        weights_dtype=hub.QuantizeDtype.INT8,
        activations_dtype=hub.QuantizeDtype.INT16,
    )
    quantized = qjob.get_target_model()
    cjob = hub.submit_compile_job(model=quantized, device=device, options=f"--target_runtime {a.target}")
    target = cjob.get_target_model()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = target.download(str(out / f"{Path(a.onnx).stem}_w8a16"))
    print(f"downloaded {path}")
    pjob = hub.submit_profile_job(model=target, device=device)
    print("profile job:", pjob.url)


if __name__ == "__main__":
    main()
