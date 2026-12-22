"""Prometheus exporter."""
from prometheus_client import CollectorRegistry, Gauge, start_http_server

from src.config import settings


def start_exporter() -> tuple[CollectorRegistry, Gauge]:
    registry = CollectorRegistry()
    f1_gauge = Gauge(
        "model_f1_score",
        "F1 score of the credit model",
        ["dataset", "sex"],
        registry=registry,
    )
    start_http_server(settings.prometheus_port, registry=registry)
    return registry, f1_gauge


def publish_f1(
    gauge: Gauge,
    dataset: str,
    sex: str,
    value: float,
) -> None:
    gauge.labels(dataset=dataset, sex=sex).set(value)