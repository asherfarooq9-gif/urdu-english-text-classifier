# Base image pinned by digest (python:3.12-slim index digest, resolved from the Docker registry API).
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
RUN pip install -r requirements.txt

COPY src ./src
RUN pip install --no-deps .

# Non-root runtime user. The model is NOT baked in: mount it read-only at /app/models.
RUN useradd --system --uid 10001 --no-create-home app && mkdir -p /app/models && chown app /app/models
USER app

ENV URDUCLF_HOST=0.0.0.0 URDUCLF_MODEL_PATH=/app/models/baseline.joblib
EXPOSE 8000
# Binding 0.0.0.0 requires URDUCLF_API_KEY; the server refuses to start without it.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD \
  python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["urduclf", "serve"]
