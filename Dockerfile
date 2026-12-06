FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    PETCOLOR_DATA_DIR=/data PETCOLOR_DEMO_DIR=/app/demo \
    MPLCONFIGDIR=/tmp/matplotlib XDG_CACHE_HOME=/tmp/cache
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements.lock.txt requirements-web.lock.txt ./
COPY src ./src
COPY config ./config
COPY data/reference ./data/reference
RUN pip install --no-cache-dir -r requirements.lock.txt -r requirements-web.lock.txt && pip install --no-cache-dir --no-deps .
RUN python -c "from colorimetry.cloud_runtime import build_demo_assets; build_demo_assets('/app/demo')"
RUN useradd --uid 10001 --create-home petcolor && mkdir -p /data
# Root initializes the mounted volume, then cloud_runtime drops to UID 10001.
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/readyz',timeout=4)"
CMD ["python", "-m", "colorimetry.cloud_runtime"]
