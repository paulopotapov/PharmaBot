from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuration from environment variables; nothing secret has a default."""

    database_url: str = "postgresql://pharmabot@localhost:5432/pharmabot"
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    operator_password: str = ""  # empty disables every operator action
    session_secret: str = ""
    session_hours: int = 12
    step_seconds: float = 2.0  # wall-clock seconds per simulated operating hour
    mlflow_public_url: str = ""
    allowed_origins: str = ""
    metrics_port: int = 0  # workers serve Prometheus metrics here, 0 turns it off
    otlp_endpoint: str = ""  # traces go here, for example http://tempo:4318
    seed_models_dir: str = "machine-learning/artifacts"


@lru_cache
def settings() -> Settings:
    return Settings()
