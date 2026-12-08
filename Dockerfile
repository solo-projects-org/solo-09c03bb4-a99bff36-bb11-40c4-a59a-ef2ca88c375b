# CPU-only PyTorch for float64 training.
#   docker build -t dual-tower-train .
# or use docker compose (see docker-compose.yml).
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Build-arg overrides are useful behind slow mirrors, e.g.:
#   --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG TORCH_VERSION=2.5.1+cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG PIP_INDEX_URL=https://pypi.org/simple

# CPU PyTorch first (the +cpu wheel is ~170 MB; no CUDA libraries).
RUN pip install --no-cache-dir \
        --index-url "${TORCH_INDEX_URL}" \
        --extra-index-url "${PIP_INDEX_URL}" \
        "torch==${TORCH_VERSION}"

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" -r requirements.txt

COPY app ./app
COPY samples ./samples

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=4s --start-period=25s --retries=5 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

# The fixed-init dual-tower service; configuration comes from environment vars
# (see docker-compose.yml / app/config.py).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
