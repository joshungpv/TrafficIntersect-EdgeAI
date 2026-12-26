# Shortcuts for TrafficIntersect-EdgeAI. Run `make help`.
COMPOSE ?= docker compose
EXEC = $(COMPOSE) exec edge

.PHONY: help build up down restart logs ps test model video demo rtsp usb device status alerts watch shell dummy-conflictnet bench

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

build:           ## build the edge image
	$(COMPOSE) build

up:              ## start the stack (Web UI on http://localhost:8000)
	$(COMPOSE) up -d --build

down:            ## stop everything
	$(COMPOSE) --profile rtsp down

restart:         ## restart the edge service
	$(COMPOSE) restart edge

logs:            ## follow logs
	$(COMPOSE) logs -f --tail=100

ps:              ## container status
	$(COMPOSE) ps

test:            ## run the test suite inside the container
	$(COMPOSE) run --rm --no-deps edge pytest -q

model:           ## export the public YOLO26n to models/yolo26n.onnx (YOLO_MODEL=yolo11n.pt to change)
	$(COMPOSE) --profile tools run --rm model-export

video:           ## download public sample street videos into data/videos
	./scripts/fetch_sample_video.sh

demo: video model up   ## full flow with the public YOLO model and a real street video

rtsp:            ## start the RTSP simulator and point the edge at it
	$(COMPOSE) --profile rtsp up -d rtsp-sim
	$(EXEC) tie source set rtsp://rtsp-sim:8554/cam1

usb:             ## start with /dev/video0 mapped (then: make shell, tie source set 0)
	$(COMPOSE) -f docker-compose.yml -f docker-compose.usb.yml up -d --build

device:          ## start on the Qualcomm board with the QNN NPU backend (see README)
	$(COMPOSE) -f docker-compose.yml -f docker-compose.device.yml up -d --build

status:          ## server status from the CLI
	$(EXEC) tie status

alerts:          ## follow alerts from the CLI
	$(EXEC) tie alerts -f

watch:           ## live stats and alerts from the WebSocket
	$(EXEC) tie watch

bench:           ## model latency on this machine
	$(EXEC) tie bench

dummy-conflictnet: ## write a test ConflictNet to models/conflictnet.onnx
	$(EXEC) tie models dummy conflictnet

shell:           ## shell inside the edge container
	$(EXEC) bash
