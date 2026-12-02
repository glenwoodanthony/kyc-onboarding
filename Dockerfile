# syntax=docker/dockerfile:1
#
# The API, the capture app and the reviewer dashboard, with PP-OCR on CPU.
# Built and run by compose.yaml; see the README's "Docker Compose" section.

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.12-slim-bookworm

# OpenCV (pulled in by PaddleOCR) needs libGL and GLib; Paddle needs OpenMP.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Extra CA certificates (*.crt) for networks that intercept HTTPS, such as some
# antivirus products. The folder is git-ignored and normally holds only a README.
COPY docker/certs/ /usr/local/share/ca-certificates/extra/
RUN update-ca-certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    UV_SYSTEM_CERTS=1

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall Paddle. --frozen: exactly
# uv.lock. ocr-cpu, not ocr: no CUDA, no PaddleOCR-VL.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ocr-cpu --no-install-project

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data/uploads /home/app/.paddlex \
    && chown app /data/uploads /home/app/.paddlex

COPY api/ api/
COPY prompts/ prompts/
COPY capture/ capture/
COPY reviewer/ reviewer/
COPY scripts/add_reviewer.py scripts/add_reviewer.py

USER app

# Download the PP-OCR models (about 21 MB) at build time into ~/.paddlex. Compose
# mounts a named volume there, which Docker seeds from the image on first start.
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
RUN python -c "from api.ocr import _ppocr_pipeline; _ppocr_pipeline()"

ENV UPLOAD_DIR=/data/uploads
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/health', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8765"]
