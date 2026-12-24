# API, ingestion, inference, migration and simulator: same image, different command.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY infrastructure/docker/constraints.txt pyproject.toml ./
COPY telemetry-simulator telemetry-simulator
COPY data-pipeline data-pipeline
COPY robot-adapters robot-adapters
COPY backend backend
COPY machine-learning machine-learning
COPY mlops mlops
RUN pip install --no-cache-dir -c constraints.txt ".[backend]"
RUN useradd --uid 10001 --no-create-home app && mkdir /state && chown app /state
USER 10001
# Only the frontend proxy can reach this port, so its client address is trusted.
CMD ["uvicorn", "pharmabot_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--forwarded-allow-ips", "*"]
