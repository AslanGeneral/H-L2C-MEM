FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip g++ make git ca-certificates && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements-gpu.txt Makefile README.md ./
COPY hl2c_adapter ./hl2c_adapter
COPY cpp ./cpp
COPY scripts ./scripts
COPY docs ./docs

RUN pip install --upgrade pip && \
    pip install -r requirements-gpu.txt && \
    pip install -e . --no-deps && \
    make build-avx2

# Build T4 sm_75 CUDA spin-poll bridge inside CUDA image
RUN make build-t4-cuda || true

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

ENTRYPOINT ["python", "scripts/export_and_serve.py"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
