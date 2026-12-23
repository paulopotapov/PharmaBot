# Training worker. Separate from the backend image because PyTorch is large.
FROM python:3.13-slim
# CPU wheels by default; pass another index for CUDA builds.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
WORKDIR /app
COPY infrastructure/docker/constraints.txt pyproject.toml ./
RUN pip install --no-cache-dir -c constraints.txt --index-url "$TORCH_INDEX" \
      --extra-index-url https://pypi.org/simple torch
COPY telemetry-simulator telemetry-simulator
COPY backend backend
COPY machine-learning machine-learning
COPY mlops mlops
RUN pip install --no-cache-dir -c constraints.txt ".[backend,training]"
RUN useradd --uid 10001 --no-create-home app
USER 10001
CMD ["python", "-m", "pharmabot_mlops.trainer"]
