FROM python:3.13-slim
COPY infrastructure/docker/constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt mlflow
RUN useradd --uid 10001 --create-home app && mkdir /mlflow && chown app /mlflow
USER 10001
# Only tracking is used here. The job runners for MLflow's other features take over 1 GB.
ENV MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts"]
