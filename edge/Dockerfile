# TrafficIntersect-EdgeAI edge service (FastAPI + pipeline + Web UI)
# Builds for linux/amd64 (dev machines) and linux/arm64 (Qualcomm boards).
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# No apt packages needed: the opencv-python-headless and onnxruntime wheels bundle their libraries.
WORKDIR /app
COPY edge/requirements.txt edge/requirements-dev.txt ./
RUN pip install -r requirements.txt onnx

# Optional: drop an onnxruntime build with the QNN Execution Provider (or any other
# wheel) into ./wheels and it replaces the stock onnxruntime. See README.
COPY wheels/ /tmp/wheels/
RUN if ls /tmp/wheels/*.whl >/dev/null 2>&1; then \
      pip uninstall -y onnxruntime && pip install /tmp/wheels/*.whl; \
    fi && rm -rf /tmp/wheels

COPY edge/ /app/
RUN pip install --no-deps . && mkdir -p /models /data/videos /data/alerts

ARG INSTALL_DEV=false
RUN if [ "$INSTALL_DEV" = "true" ]; then pip install pytest httpx; fi

ENV TIE_CONFIG=/config/config.yaml
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)" || exit 1
CMD ["tie", "serve", "--host", "0.0.0.0", "--port", "8000"]
