#!/usr/bin/env python3
"""Export a YOLO model (public or your own trained weights) to ONNX for this project.

Run on your training machine (needs `pip install ultralytics onnx onnxslim`):

    python scripts/export_yolo_onnx.py yolo26n.pt                 # public COCO model
    python scripts/export_yolo_onnx.py runs/detect/train/weights/best.pt --out models/yolo26n.onnx

Then copy the .onnx into models/ on the device. The server reloads it by itself.
Class names are stored in the ONNX metadata, so the server picks them up.
Without Python, `docker compose --profile tools run --rm model-export` does the same for public models.
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="yolo26n.pt (downloaded automatically) or your best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", default=None, help="destination .onnx (default: models/<name>.onnx)")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights)
    path = Path(model.export(format="onnx", imgsz=a.imgsz, opset=a.opset, simplify=True, dynamic=False))
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / "models" / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != out.resolve():
        shutil.copy2(path, out)
    print(f"wrote {out}")
    print("classes:", model.names)


if __name__ == "__main__":
    main()
