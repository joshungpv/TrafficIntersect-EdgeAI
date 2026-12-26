# models/

This folder is mounted into the container at `/models`. Files here are not committed.

| File | Used by | Without it |
|---|---|---|
| `yolo26n.onnx` | detector (`detector.model_path`) | motion detector (background subtraction) |
| `conflictnet.onnx` | ConflictNet (`conflict.model_path`) | physics heuristic (closest point of approach) |

Drop a new file in (same name, or change the path in `config/config.yaml`) and the server
reloads within ~5 seconds. If the new model fails to load, the previous one keeps running and
the error shows in `tie status` and in the Web UI.

Get the public YOLO26n: `docker compose --profile tools run --rm model-export`
Test ConflictNet path without training: `docker compose exec edge tie models dummy conflictnet`
