"""Экспорт F1 в Prometheus."""

from __future__ import annotations

import os

from prometheus_client import CollectorRegistry, Gauge, start_http_server
from sklearn.metrics import f1_score

import pandas as pd


def make_registry() -> tuple[CollectorRegistry, Gauge]:
    """Создаёт изолированный реестр и Gauge для F1."""
    registry = CollectorRegistry()
    gauge = Gauge(
        "model_f1_score",
        "F1 score of the credit model",
        ["dataset", "sex"],
        registry=registry,
    )
    return registry, gauge


def publish_f1(
    gauge: Gauge,
    y_true: pd.Series,
    y_pred: pd.Series,
    dataset_label: str,
    sex: pd.Series | None = None,
) -> None:
    """Публикует общий F1 и (опционально) F1 по группам пола."""
    gauge.labels(dataset=dataset_label, sex="all").set(
        float(f1_score(y_true, y_pred, zero_division=0))
    )

    if sex is None:
        return

    for group in ("male", "female"):
        mask = sex == group
        if mask.sum() > 0:
            gauge.labels(dataset=dataset_label, sex=group).set(
                float(f1_score(y_true[mask], y_pred[mask], zero_division=0))
            )


def start_server(registry: CollectorRegistry) -> int:
    """Запускает HTTP-сервер метрик и возвращает порт."""
    port = int(os.getenv("PROMETHEUS_PORT", "8000"))
    start_http_server(port, registry=registry)
    return port
