"""Конфигурация из .env."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    prometheus_port: int = 8000
    prometheus_url: str = "http://localhost:9090"
    alertmanager_url: str = "http://localhost:9093"

    random_seed: int = 42
    test_size: float = 0.3
    drift_good_ratio: float = 0.90
    f1_threshold: float = 0.80


settings = Settings()