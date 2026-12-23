# API, ingestion, inference, migration and simulator: same image, different command.
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY infrastructure/docker/constraints.txt pyproject.toml ./
COPY telemetry-simulator telemetry-simulator
COPY backend backend
COPY machine-learning machine-learning
COPY mlops mlops
RUN pip install --no-cache-dir -c constraints.txt ".[backend]"
RUN useradd --uid 10001 --no-create-home app && mkdir /state && chown app /state
USER 10001
# Only the frontend proxy can reach this port, so its client address is trusted.
CMD ["uvicorn", "pharmabot_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--forwarded-allow-ips", "*"]
