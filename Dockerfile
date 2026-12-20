# Open Enhance — self-hosted speech enhancer
# Build CPU image (default):   docker build -t open-enhance .
# Build CUDA image:            docker build --build-arg TORCH=cuda -t open-enhance:cuda .
FROM python:3.11-slim

ARG TORCH=cpu
ARG PRELOAD_MODELS=1
ENV PYTHONUNBUFFERED=1 \
    OE_HOST=0.0.0.0 OE_PORT=8000 OE_DATA_DIR=/data \
    HF_HOME=/models/hf TORCH_HOME=/models/torch

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o /tmp/req.txt \
 && if [ "$TORCH" = "cpu" ]; then \
      uv pip install --system -r /tmp/req.txt --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match ; \
    else uv pip install --system -r /tmp/req.txt ; fi

COPY server ./server
COPY web ./web
COPY scripts ./scripts
COPY docs ./docs
# Bake model weights into the image so it works offline (set PRELOAD_MODELS=0 to download on first use).
RUN if [ "$PRELOAD_MODELS" = "1" ] && [ -f scripts/download_models.py ]; then python scripts/download_models.py || true; fi

VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["python", "-m", "server.app"]
