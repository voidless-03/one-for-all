FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    S1_ONNX_BUNDLE=/models/ofa-core-150m \
    S1_ONNX_THREADS=2 \
    OFA_MODELS_DIR=/models

WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin ofa

COPY pyproject.toml README.md /app/

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      torch fastapi uvicorn pydantic numpy pillow onnxruntime "tokenizers>=0.20,<0.23" httpx

COPY system_one /app/system_one
COPY web/demo /app/web/demo

RUN pip install --no-cache-dir --no-deps -e . \
 && chown -R ofa:ofa /app

USER ofa
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=4)"

CMD ["ofa", "serve", "--host", "0.0.0.0", "--port", "8090", "--bundle", "/models/ofa-core-150m", "--threads", "2"]
