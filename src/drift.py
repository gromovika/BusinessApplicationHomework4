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
    """Создаем дрейф данных."""
    rng = np.random.default_rng(random_state)

    # 1. Сдвиг классов (передискретизация good)
    good_idx = y[y == 1].index.to_numpy()
    bad_idx = y[y == 0].index.to_numpy()
    n_total = len(y)
    n_good = int(n_total * target_good_ratio)
    n_bad = n_total - n_good
    
    sampled_good = rng.choice(good_idx, size=n_good, replace=True)
    sampled_bad = rng.choice(bad_idx, size=n_bad, replace=True)
    idx = np.concatenate([sampled_good, sampled_bad])
    rng.shuffle(idx)
    
    X_drift = X.loc[idx].reset_index(drop=True).copy()
    y_drift = y.loc[idx].reset_index(drop=True)

    # 2. Сдвиг признаков
    # Числовые: умножаем на случайный коэффициент от 3 до 10
    numeric_cols = X_drift.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        X_drift[col] = X_drift[col] * rng.uniform(3.0, 10.0)

    # Категориальные: заменяем случайные 70% значений на первое попавшееся
    cat_cols = X_drift.select_dtypes(include=["category", "object"]).columns
    for col in cat_cols:
        mask = rng.random(len(X_drift)) < 0.7
        # Берем случайную категорию из этой же колонки
        random_val = X_drift[col].dropna().sample(1, random_state=random_state).values[0]
        X_drift.loc[mask, col] = random_val

def detect_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> DriftResult:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    result = snapshot.dict()

    dataset_drift = False
    drift_share = 0.0
    drifted_columns: list[str] = []

    for metric in result.get("metrics", []):
        metric_name = str(metric.get("metric_name", ""))
        value = metric.get("value", {})

        # 1. Ищем общую статистику
        if "DriftedColumnsCount" in metric_name and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
            dataset_drift = value.get("count", 0) > 0  # Если есть хоть один дрейф

        # 2. Ищем конкретные колонки
        if "ValueDrift" in metric_name:
            config = metric.get("config", {})
            column = str(config.get("column", ""))
            
            # В Evidently 0.7+ value — это словарь с результатами теста
            if isinstance(value, dict):
                # Проверяем флаг, который ставит сам Evidently
                if value.get("drift_detected", False):
                    drifted_columns.append(column)
            # В некоторых версиях value — это просто p-value
            elif isinstance(value, (int, float)) and value < 0.05:
                drifted_columns.append(column)

    if len(drifted_columns) > 0:
        dataset_drift = True
        if drift_share == 0.0:
            # Считаем долю вручную (сколько нашли / всего колонок)
            drift_share = len(drifted_columns) / len(ref_df.columns)

    return DriftResult(
        dataset_drift=dataset_drift,
        drift_share=drift_share,
        drifted_columns=drifted_columns,
    )
