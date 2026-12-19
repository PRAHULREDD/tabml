# API image. Sandbox mode inside this container is "local" (rlimits). The container is the isolation boundary.
# For Docker-isolated training, run the API on the host instead and build Dockerfile.sandbox (see README).
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tabml /app/tabml
ENV PYTHONDONTWRITEBYTECODE=1 TABML_SANDBOX=local TABML_RUNS_DIR=/data/runs
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "tabml.api:app", "--host", "0.0.0.0", "--port", "8000"]
