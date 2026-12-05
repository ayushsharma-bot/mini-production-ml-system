# Optional container for the scoring service (serves the committed artifacts).
#   docker build -t fraud-scoring .
#   docker run --rm -p 8000:8000 fraud-scoring
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY serving/ serving/
COPY monitoring/ monitoring/
COPY artifacts/ artifacts/

RUN useradd --create-home appuser
USER appuser

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
# One worker per container: /metrics counters live in process memory, so scale out with
# container replicas (or a Prometheus multiprocess collector) rather than uvicorn workers.
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
