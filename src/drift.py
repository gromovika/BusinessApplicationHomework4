"""Имитация дрейфа классов и обнаружение дрейфа через Evidently."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


@dataclass(frozen=True)
class DriftResult:
    """Результат обнаружения дрейфа."""

    dataset_drift: bool
    drift_share: float
    drifted_columns: list[str]


def simulate_class_drift(
    X: pd.DataFrame,
    y: pd.Series,
    target_good_ratio: float = 0.90,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Передискретизирует класс good, имитируя сдвиг распределения классов.

    Возвращает новые X и y с заданной долей good (target_good_ratio).
    """
    rng = np.random.default_rng(random_state)

    good_idx = y[y == 1].index.to_numpy()
    bad_idx = y[y == 0].index.to_numpy()

    n_total = len(y)
    n_good = int(n_total * target_good_ratio)
    n_bad = n_total - n_good

    sampled_good = rng.choice(good_idx, size=n_good, replace=True)
    sampled_bad = rng.choice(bad_idx, size=n_bad, replace=True)

    idx = np.concatenate([sampled_good, sampled_bad])
    rng.shuffle(idx)

    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


def detect_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
) -> DriftResult:
    """Запускает Evidently DataDriftPreset и извлекает результат.

    В Evidently >= 0.7 Report.run() возвращает Snapshot, а не Report.
    Результаты извлекаются через snapshot.dict().
    """
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    result = snapshot.dict()

    dataset_drift = False
    drift_share = 0.0
    drifted_columns: list[str] = []

    for metric in result.get("metrics", []):
        metric_name = str(metric.get("metric_name", ""))
        value = metric.get("value", {})

        if "DriftedColumnsCount" in metric_name and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
            dataset_drift = drift_share >= 0.5

        if "ValueDrift" in metric_name:
            config = metric.get("config", {})
            column = str(config.get("column", ""))
            if column:
                drifted_columns.append(column)

    return DriftResult(
        dataset_drift=dataset_drift,
        drift_share=drift_share,
        drifted_columns=drifted_columns,
    )
