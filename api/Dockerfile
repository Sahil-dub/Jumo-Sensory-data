# FastAPI service for the Option A NC recommender.
FROM python:3.12-slim

WORKDIR /app

# install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the service and the bundled models
COPY main.py .
COPY model_artifacts/ ./model_artifacts/

ENV MODEL_DIR=/app/model_artifacts
EXPOSE 8000

# healthcheck hits the /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]