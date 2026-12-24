# Training worker. Separate from the backend image because PyTorch is large.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
# CPU wheels by default; pass another index for CUDA builds.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
WORKDIR /app
COPY infrastructure/docker/constraints.txt pyproject.toml ./
RUN pip install --no-cache-dir -c constraints.txt --index-url "$TORCH_INDEX" \
      --extra-index-url https://pypi.org/simple torch
COPY telemetry-simulator telemetry-simulator
COPY data-pipeline data-pipeline
COPY robot-adapters robot-adapters
COPY backend backend
COPY machine-learning machine-learning
COPY mlops mlops
RUN pip install --no-cache-dir -c constraints.txt ".[backend,training]"
RUN useradd --uid 10001 --no-create-home app
USER 10001
CMD ["python", "-m", "pharmabot_mlops.trainer"]
