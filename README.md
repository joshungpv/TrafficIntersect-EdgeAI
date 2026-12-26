# TrafficIntersect-EdgeAI

Cảnh báo sớm va chạm giao thông tại giao lộ, chạy trên thiết bị biên (Arduino VENTUNO Q · Qualcomm NPU), triển khai bằng Docker Compose.

![Dashboard: video có khung, ID, tốc độ, đường nối cặp có nguy cơ và danh sách cảnh báo](docs/images/ui-overview.png)

```
Camera / Video 4K ──► YOLO26n ──► Homography ──► GreedyTracker ──► ConflictNet ──► Alerts & JSONL
 (file · RTSP · USB)   NPU/CPU      ảnh → mét       ghép track,        điểm rủi ro      file + WebSocket
                                                    vận tốc m/s        từng cặp
                                       ▲                                                 │
                     FastAPI (REST + WS /ws/infer) ◄──────── bbox · ID · alerts JSON ◄───┘
                                       │
                                    Web UI
```

Mọi khối trong sơ đồ đều có trong code (`edge/tie/`). Model là phần **thay được**: chưa có model hệ thống vẫn chạy đủ luồng bằng phương án dự phòng, có model thì thả file vào `models/` là xong.

| Khối | File | Khi chưa có model |
|---|---|---|
| YOLO26n detector (ONNX Runtime CPU hoặc QNN NPU) | `detector.py`, `backends.py` | Phát hiện vật chuyển động (background subtraction) |
| Homography ảnh → mặt đất (mét) | `homography.py` | Tỉ lệ phẳng `meters_per_pixel` |
| GreedyTracker (CPU) | `tracker.py` | — |
| ConflictNet (ONNX/QNN) | `conflict.py` | Công thức vật lý: điểm tiếp cận gần nhất (TTC, khoảng cách) |
| Alerts & JSONL | `alerts.py` | — |
| FastAPI, WebSocket, Web UI | `main.py`, `static/` | — |
| CLI `tie` | `cli.py` | — |

---

## 1. Chạy nhanh

Cần Docker và Docker Compose v2.

```bash
git clone https://github.com/joshungpv/TrafficIntersect-EdgeAI.git
cd TrafficIntersect-EdgeAI
docker compose up -d --build
```

Mở **http://localhost:8000**. Lần đầu không có video, hệ thống tự tạo một video giao lộ mô phỏng (`data/videos/sample.mp4`) có 3 tình huống suýt va chạm và dùng bộ phát hiện chuyển động, nên bạn thấy cảnh báo ngay mà chưa cần model.

### Chạy đủ luồng với YOLO public

```bash
make demo
# tương đương:
./scripts/fetch_sample_video.sh                         # video đường phố mẫu (CC BY 4.0) -> data/videos/
docker compose --profile tools run --rm model-export    # tải YOLO26n COCO, xuất models/yolo26n.onnx
docker compose up -d --build
```

Nếu `data/videos/sample.mp4` đã là video mô phỏng, đổi sang video thật:

```bash
docker compose exec edge tie source set /data/videos/person-bicycle-car-detection.mp4
```

Video mô phỏng vẽ ô tô bằng hình chữ nhật nên YOLO không nhận ra. Khi đã có model, hãy dùng video thật.

### Lệnh hay dùng

```bash
make help        # danh sách lệnh
make status      # tình trạng hệ thống
make alerts      # theo dõi cảnh báo
make logs        # xem log
make test        # chạy test trong container
make down        # dừng
```

---

## 2. Thư mục

```
├── docker-compose.yml          # edge + rtsp-sim (profile rtsp) + model-export (profile tools)
├── docker-compose.usb.yml      # map /dev/video0
├── docker-compose.device.yml   # chạy trên board Qualcomm với QNN NPU
├── config/config.yaml          # toàn bộ cấu hình
├── config/mediamtx.yml         # RTSP giả lập
├── models/                     # đặt .onnx ở đây (mount vào /models)
├── data/videos/                # video đầu vào (mount vào /data/videos)
├── data/alerts/                # cảnh báo alerts-YYYYMMDD.jsonl
├── wheels/                     # wheel onnxruntime-qnn cho thiết bị (tuỳ chọn)
├── scripts/                    # tải video, xuất YOLO, biên dịch qua Qualcomm AI Hub
├── docs/images/                # ảnh giao diện và kết quả trong README
└── edge/
    ├── Dockerfile
    ├── tie/                    # mã nguồn
    └── tests/                  # pytest
```

---

## 3. Web UI

| Cảnh báo trực tiếp (chế độ sáng) | Bản đồ mặt đất (chế độ tối) |
|---|---|
| ![Cảnh báo](docs/images/ui-overview.png) | ![Bản đồ](docs/images/ui-dark-map.png) |
| **YOLO26n trên video thật, tab Hệ thống** | **Tab Cài đặt** |
| ![Hệ thống](docs/images/ui-yolo-system.png) | ![Cài đặt](docs/images/ui-settings.png) |

<p align="center"><img src="docs/images/ui-mobile.png" alt="Giao diện trên điện thoại" width="300"></p>

- **Camera trực tiếp**: video kèm khung, ID track, loại xe, tốc độ km/h, vệt di chuyển, đường nối đỏ giữa cặp có nguy cơ và thời gian tới va chạm. Bật tắt từng lớp, tạm dừng (phím Space), chụp ảnh, toàn màn hình (phím F).
- **Chỉ số**: FPS, độ trễ pipeline, số đối tượng theo loại, số cảnh báo và số cảnh báo nguy hiểm.
- **Cảnh báo**: danh sách mới nhất, lọc theo mức, bấm để xem chi tiết và sao chép JSON, tải file JSONL. Có âm thanh cảnh báo (phím S).
- **Bản đồ**: vị trí trên mặt đất (mét) sau Homography, hướng và vận tốc, điểm có thể va chạm.
- **Hệ thống**: độ trễ từng bước, model đang chạy (backend, provider, kích thước đầu vào), trạng thái nguồn video và máy chủ.
- **Cài đặt**: chỉnh ngưỡng cảnh báo khi đang chạy, đổi nguồn (file, RTSP, USB), nạp lại model.

Giao diện có chế độ sáng/tối, dùng được trên điện thoại và không cần internet (không tải thư viện ngoài). Các ảnh trên chụp từ hệ thống đang chạy bằng `docker compose`, trình duyệt Chrome headless.

---

## 4. Kết quả minh hoạ

### Video giao lộ mô phỏng, chưa có model

Bộ phát hiện chuyển động và công thức vật lý (không cần file model). Video dài 20 giây có 3 tình huống cắt ngang suýt va chạm và một cặp xe chạy song song.

<p align="center"><img src="docs/images/demo-synthetic.gif" alt="Hai xe cắt ngang, hệ thống nối đỏ và báo thời gian tới va chạm" width="640"></p>

```text
$ tie run data/videos/sample.mp4
  source    file  data/videos/sample.mp4  (25.0 fps, 500 frames)
  detector  motion
  conflict  heuristic

12:48:31.333  WARNING   #1 <-> #2  moving/moving  score 0.71  TTC 1.77s  dmin 0.65m  frame 23
12:48:38.813  WARNING   #5 <-> #6  moving/moving  score 0.71  TTC 1.11s  dmin 1.04m  frame 210
12:48:46.693  WARNING   #9 <-> #10  moving/moving  score 0.62  TTC 1.19s  dmin 1.39m  frame 407

Summary
  frames_processed   500
  alerts             3
  avg_latency_ms     4.0
```

Kết quả: đúng 3 cảnh báo cho 3 tình huống, mỗi cảnh báo đến khoảng 1 đến 1,8 giây trước điểm gặp nhau, không báo cặp xe song song.

### YOLO26n public trên video đường phố thật

Model COCO của Ultralytics xuất sang ONNX, chạy CPU. Người, xe đạp và ô tô được theo dõi với ID và tốc độ. Người đang đạp xe được giữ thành hai track riêng (người và xe đạp) và không bị tính là sắp va chạm với chính chiếc xe của họ.

| Khung có vẽ kết quả | Đoạn ngắn |
|---|---|
| ![YOLO26n: ô tô, người, xe đạp](docs/images/result-yolo.jpg) | ![YOLO26n GIF](docs/images/demo-yolo.gif) |

Video này không có tình huống nguy hiểm thật nên kết quả đúng là 0 cảnh báo:

```text
$ tie run data/videos/person-bicycle-car-detection.mp4
Summary
  frames_processed   647
  alerts             0
  avg_latency_ms     26.28
  throughput_fps     36.6
```

### Tốc độ trên CPU

Đo bằng `tie bench` trên máy x86, 4 nhân Intel Xeon 2.8 GHz, khung 1920×1080, không chạy gì khác:

| Bước | Backend | Trung bình | p90 |
|---|---|---|---|
| Detector YOLO26n 640×640 | ONNX Runtime CPU | 25,9 ms | 26,8 ms |
| ConflictNet (16 cặp) | công thức vật lý | 0,02 ms | 0,02 ms |
| Homography + Tracker | CPU | dưới 0,5 ms | |

Khoảng 39 khung/giây cho riêng detector trên CPU này. Trên NPU sẽ khác, hãy đo lại bằng `tie bench` trên board.

Phát hiện trên một ảnh:

```text
$ tie infer bus.jpg
bus.jpg  5 objects
class   score  bbox x1,y1,x2,y2
bus     0.90   [9.7, 230.6, 801.1, 748.0]
person  0.85   [47.0, 397.8, 237.7, 901.6]
person  0.84   [223.6, 407.0, 345.9, 861.3]
person  0.84   [669.1, 387.3, 809.0, 880.1]
person  0.56   [0.0, 553.0, 59.7, 872.6]
```

---

## 5. CLI `tie`

Có sẵn trong container (`docker compose exec edge tie ...`) hoặc cài trên máy: `pip install ./edge`.

**Lệnh chạy cục bộ (không cần server):**

| Lệnh | Việc |
|---|---|
| `tie serve` | chạy API + Web UI |
| `tie run VIDEO [-o out.mp4]` | chạy pipeline trên file, `rtsp://...` hoặc camera; in cảnh báo, ghi JSONL và video có vẽ khung |
| `tie infer ảnh.jpg [-o thư_mục]` | phát hiện đối tượng trên ảnh |
| `tie bench` | đo độ trễ detector và ConflictNet trên máy này (so CPU với NPU) |
| `tie models list` | file trong `models/` |
| `tie models check [--detector x.onnx] [--conflict y.onnx] [--backend qnn]` | nạp và chạy thử model, in input/output và provider |
| `tie models dummy conflictnet` | tạo ConflictNet mẫu để thử đường ONNX |
| `tie config show [section]` | cấu hình đang có hiệu lực (file + biến môi trường) |
| `tie config validate` | kiểm tra nguồn, model, homography, thư mục cảnh báo |
| `tie calibrate --image-points ... --world-points ...` | tính homography, sai số, in đoạn YAML để dán |
| `tie gen-video out.mp4` | tạo video giao lộ mô phỏng |

**Lệnh điều khiển server đang chạy** (`--server http://ip:8000` hoặc biến `TIE_SERVER`):

| Lệnh | Việc |
|---|---|
| `tie status` | sức khoẻ, nguồn, model, FPS, độ trễ |
| `tie alerts [-n 20] [--level critical] [-f]` | xem cảnh báo, `-f` để theo dõi liên tục |
| `tie source get` / `tie source set rtsp://...` | xem hoặc đổi nguồn video |
| `tie reload` | nạp lại model |
| `tie set conflict threshold=0.5 cooldown_s=3` | đổi ngưỡng khi đang chạy |
| `tie watch` | theo dõi luồng WebSocket: cảnh báo và thống kê mỗi giây |

Mọi lệnh có `--json` để dùng trong script. Lệnh cục bộ nhận `--set section.key=value` để ghi đè cấu hình.

```bash
# Ví dụ: xử lý video offline, xuất video có vẽ khung và file cảnh báo
docker compose exec edge tie run /data/videos/person-bicycle-car-detection.mp4 \
  -o /data/out/annotated.mp4 --alerts-dir /data/out
```

---

## 6. API

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/health` | trạng thái, nguồn, model, thống kê |
| GET | `/api/config` | cấu hình hiện tại |
| PATCH | `/api/config` | `{"section": "conflict", "values": {"threshold": 0.5}}` (detector, conflict, pipeline) |
| GET | `/api/stats` | FPS, số khung, độ trễ |
| GET | `/api/models` | thông tin model |
| POST | `/api/models/reload` | nạp lại model (lỗi thì giữ model cũ) |
| GET / POST | `/api/source` | xem / đổi nguồn: `{"type": "rtsp", "uri": "rtsp://..."}` |
| GET | `/api/alerts?limit=&since=&level=` | cảnh báo gần đây |
| GET | `/api/alerts/files`, `/api/alerts/files/{name}`, `/api/alerts/export` | file JSONL |
| GET | `/api/last` | kết quả khung gần nhất (không kèm ảnh) |
| POST | `/api/infer` | gửi ảnh (multipart `file`), nhận detection |
| WS | `/ws/infer` | luồng kết quả, mỗi khung một JSON kèm ảnh JPEG base64 |
| WS | `/ws/infer?mode=push` | client gửi ảnh JPEG/PNG dạng binary, nhận JSON từng khung (tracker riêng) |

Tài liệu tương tác: **http://localhost:8000/docs**.

Một tin nhắn WebSocket:

```json
{
  "type": "result", "frame_id": 812, "ts": 1798285875.5, "fps": 15.0,
  "image_size": [1920, 1080], "preview_scale": 0.5, "jpeg": "<base64>",
  "tracks": [{"id": 7, "cls": "car", "score": 0.88, "bbox": [640.0, 410.5, 820.2, 530.0],
              "ground": [12.4, 3.1], "velocity": [-6.2, 0.4], "speed_mps": 6.21, "confirmed": true}],
  "conflicts": [{"track_ids": [7, 9], "score": 0.82, "ttc_s": 1.4, "min_distance_m": 0.6, "meeting_point": [8.1, 3.5]}],
  "alerts": [],
  "latency_ms": {"detector": 24.1, "homography": 0.02, "tracker": 0.1, "conflict": 0.3, "alerts": 0.0, "total": 24.6}
}
```

Một dòng trong `data/alerts/alerts-YYYYMMDD.jsonl`:

```json
{"id": "a1b2c3d4e5f6", "ts": "2026-12-26T11:42:16.158+00:00", "epoch": 1798285336.158, "frame_id": 23,
 "source": "/data/videos/sample.mp4", "type": "collision_risk", "level": "warning", "score": 0.714,
 "ttc_s": 1.77, "min_distance_m": 0.65, "meeting_point": [31.2, -19.6], "track_ids": [1, 2],
 "objects": [{"id": 1, "cls": "car", "speed_mps": 13.0}, {"id": 2, "cls": "car", "speed_mps": 11.5}]}
```

---

## 7. Cập nhật model

### Detector (YOLO bạn tự train)

1. Train bằng Ultralytics trên dữ liệu của bạn (ví dụ FLUID).
2. Xuất ONNX: `python scripts/export_yolo_onnx.py runs/detect/train/weights/best.pt --out models/yolo26n.onnx`
3. Chép vào `models/`. Server tự nạp lại sau khoảng 5 giây (hoặc `tie reload`, hoặc nút trong Web UI). Nếu model mới lỗi, model cũ vẫn chạy và lỗi hiện ở `tie status`.
4. Kiểm tra: `docker compose exec edge tie models check` và `tie bench`.

Định dạng được hỗ trợ tự động:
- Đầu ra `[1, N, 6]` end-to-end (YOLO26/YOLOv10, không cần NMS): `x1 y1 x2 y2 score class`
- Đầu ra `[1, 4+nc, 8400]` hoặc `[1, 8400, 4+nc]` kiểu YOLOv8/YOLO11 (có NMS theo lớp). Bản xuất ONNX mặc định của YOLO26 có dạng này.
- Đầu vào NCHW hoặc NHWC, float32/float16/uint8, kích thước đọc từ model.
- Tên lớp đọc từ metadata ONNX của Ultralytics, ghi đè được bằng `detector.class_names`. Lọc lớp bằng `detector.keep_classes` (để `[]` nếu muốn giữ mọi lớp).

Đổi tên file thì sửa `detector.model_path` trong `config/config.yaml` hoặc đặt `TIE__DETECTOR__MODEL_PATH` trong `.env`.

### ConflictNet

Đặt `models/conflictnet.onnx`. Hợp đồng vào/ra (chi tiết trong `edge/tie/conflict.py`):

- **Đầu vào** `[N, 12]` float32, mỗi dòng một cặp track, tính trên mặt đất (mét, m/s), đúng thứ tự:
  `dx, dy, dvx, dvy, distance, closing_speed, t_cpa, d_cpa, speed_a, speed_b, cos_heading, sin_heading`
- **Đầu ra** `[N]`, `[N, 1]` (xác suất hoặc logit, tự nhận) hoặc `[N, 2]` logit (cột 1 = có xung đột).
- Model có batch cố định (thường gặp sau khi biên dịch cho NPU, ví dụ `[1, 12]`) vẫn chạy, hệ thống tự chia batch.

Để tạo dữ liệu huấn luyện đúng định dạng, dùng `tie.conflict.pair_features()` trên các track của bạn. Thử đường ONNX trước khi có model thật: `make dummy-conflictnet`.

### Biên dịch cho NPU bằng Qualcomm AI Hub

`scripts/aihub_compile.py` lượng tử hoá W8A16 (trọng số int8, kích hoạt int16) bằng ảnh hiệu chuẩn rồi biên dịch cho thiết bị. Cần tài khoản AI Hub (`pip install qai-hub`, `qai-hub configure --api_token ...`). Script này là **mẫu, chưa chạy thử** trong dự án.

```bash
python scripts/aihub_compile.py models/yolo26n.onnx --calib data/calib --device "<tên thiết bị trên AI Hub>"
```

### Về định dạng DLC

Sơ đồ ghi "QNN DLC". Dự án nạp model qua **ONNX Runtime với QNN Execution Provider**, nên hãy dùng các đích ONNX của AI Hub (`--target onnx` cho QDQ ONNX, hoặc `precompiled_qnn_onnx`). Hai đích này vẫn chạy trên HTP (NPU) qua cùng thư viện QNN. Nếu bắt buộc dùng `.dlc`, cần thêm một backend gọi QAIRT runtime: viết một lớp có `run()` giống `Session` trong `edge/tie/backends.py` và đăng ký trong `build_detector`.

---

## 8. Chạy trên thiết bị (Qualcomm NPU)

```bash
docker compose -f docker-compose.yml -f docker-compose.device.yml up -d --build
```

Cần chuẩn bị:

1. **onnxruntime có QNN EP cho linux/aarch64**: bản trên PyPI cho Linux không có QNN EP, cần build ONNX Runtime với `--use_qnn` (hoặc lấy bản của nhà sản xuất board). Đặt file `.whl` vào `wheels/`, khi build image nó thay cho onnxruntime mặc định.
2. **Thư viện QAIRT/QNN** trên máy chủ: đặt đường dẫn vào `QNN_LIB_DIR` (chứa `libQnnHtp.so`, `libQnnHtpV*Stub.so`, `libQnnSystem.so`) và `QNN_DSP_DIR` (skel cho Hexagon) trong `.env`.
3. **Model lượng tử hoá** (QDQ W8A16) trong `models/`.

`detector.backend: auto` tự chọn `qnn` khi QNN EP có mặt và file model tồn tại. Kiểm tra bằng `tie models check` (dòng `providers` phải có `QNNExecutionProvider`) và so tốc độ bằng `tie bench`. Đặt `qnn.disable_cpu_fallback: true` nếu muốn báo lỗi khi có lớp không chạy được trên NPU, thay vì âm thầm chạy CPU.

Tên thiết bị `/dev/fastrpc-*`, đường dẫn thư viện và phiên bản Hexagon khác nhau theo board, nên kiểm tra lại trong `docker-compose.device.yml`.

---

## 9. Nguồn video

| Loại | Cách đặt |
|---|---|
| File | `TIE__SOURCE__TYPE=file`, `TIE__SOURCE__URI=/data/videos/xxx.mp4` (đặt video vào `data/videos/`) |
| RTSP | `TIE__SOURCE__TYPE=rtsp`, `TIE__SOURCE__URI=rtsp://user:pass@ip:554/stream` |
| USB | `docker compose -f docker-compose.yml -f docker-compose.usb.yml up -d`, rồi `tie source set 0` |

Thử RTSP không cần camera: `make rtsp` chạy máy chủ RTSP giả lập phát lại `data/videos/sample.mp4` ở `rtsp://rtsp-sim:8554/cam1` và chuyển hệ thống sang nguồn đó. Mất kết nối RTSP thì hệ thống tự kết nối lại.

Video 4K: ảnh vào detector qua letterbox (640×640), ảnh xem trước gửi lên Web UI được thu nhỏ (`pipeline.preview_max_width`), còn tọa độ vẫn tính trên độ phân giải gốc. Giảm `pipeline.process_fps` nếu thiết bị không kịp.

## 10. Hiệu chỉnh Homography

Chọn ít nhất 4 điểm trên mặt đường mà bạn biết khoảng cách thật (vạch kẻ, góc vỉa hè). Lấy tọa độ pixel trên ảnh **ở độ phân giải gốc** và tọa độ mét tương ứng:

```bash
docker compose exec edge tie calibrate \
  --image-points "412,980;1510,968;1288,520;640,528" \
  --world-points "0,0;14,0;14,30;0,30" --test 960,700
```

Lệnh in sai số và đoạn YAML để dán vào `config/config.yaml`, sau đó chạy `docker compose restart edge`. Tốc độ, TTC và khoảng cách chỉ đúng khi homography đúng.

## 11. Cấu hình

Toàn bộ khoá và giá trị mặc định ở `edge/tie/config.py`, bản dùng thật ở `config/config.yaml`. Mọi khoá ghi đè được bằng biến môi trường `TIE__<SECTION>__<KEY>` trong `.env` (xem `.env.example`). Một số ngưỡng đổi được khi đang chạy qua Web UI, `tie set` hoặc `PATCH /api/config`.

| Khoá | Ý nghĩa |
|---|---|
| `conflict.threshold` | điểm rủi ro tối thiểu để cảnh báo |
| `conflict.critical_score` | từ mức này trở lên là "nguy hiểm" |
| `conflict.ttc_threshold_s`, `conflict.min_distance_m` | dùng cho công thức vật lý khi chưa có ConflictNet |
| `conflict.cooldown_s` | mỗi cặp chỉ cảnh báo một lần trong khoảng này |
| `conflict.max_box_overlap` | bỏ qua cặp chồng lên nhau (phát hiện trùng); người ngồi trên xe đạp/xe máy cũng được bỏ qua |
| `tracker.min_hits` | số khung trước khi track được xác nhận |

## 12. Kiểm thử

```bash
make test                                                     # trong container
cd edge && pip install -r requirements-dev.txt && pytest -q   # trên máy
```

Test bao phủ: cấu hình, homography, tracker (gồm giữ người và xe đạp thành hai track), chấm điểm xung đột (cắt ngang, song song, người đi xe đạp), hậu xử lý YOLO (cả hai định dạng), backend ONNX với model nhỏ tự tạo, ghi JSONL và chống trùng, API REST, WebSocket (cả hai chế độ), đổi nguồn, nạp lại model, và một lần chạy đủ luồng trên video mô phỏng.

## 13. Đã kiểm tra và chưa kiểm tra

Đã chạy thật trên máy x86 (CPU 4 nhân):
- `docker compose up` với video mô phỏng: phát hiện đúng 3 tình huống suýt va chạm, không báo cặp xe chạy song song.
- YOLO26n public (ONNX, CPU) trên video đường phố mẫu: khoảng 26 ms/khung, theo dõi người, xe đạp, ô tô.
- Web UI mở bằng Chrome headless ở cỡ máy tính và điện thoại, chế độ sáng và tối (ảnh ở mục 3).
- Nguồn RTSP qua máy chủ giả lập, tự nạp lại model khi thả file vào `models/`, các lệnh CLI, 26 test.

Chưa kiểm tra:
- **Phần cứng NPU thật** (Arduino VENTUNO Q, QNN HTP): `docker-compose.device.yml` và backend `qnn` viết theo tài liệu ONNX Runtime QNN EP, chưa chạy trên board.
- `scripts/aihub_compile.py` (cần tài khoản Qualcomm AI Hub).
- Camera USB (môi trường thử không có camera).

## Giấy phép dữ liệu và model

- Trọng số YOLO26 public của Ultralytics theo giấy phép **AGPL-3.0** (hoặc giấy phép doanh nghiệp của Ultralytics). Kiểm tra điều kiện này trước khi dùng thương mại.
- Video mẫu tải bằng `scripts/fetch_sample_video.sh` là của Intel IoT DevKit, giấy phép **CC BY 4.0**. Ảnh `docs/images/result-yolo.jpg` và `demo-yolo.gif` cắt từ video `person-bicycle-car-detection.mp4` của bộ này (https://github.com/intel-iot-devkit/sample-videos), có vẽ thêm kết quả nhận dạng.
- File model và video không được đưa vào repo.
