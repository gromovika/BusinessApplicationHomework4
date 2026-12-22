"""Загрузка credit-g и имитация дрейфа классов и признаков."""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import settings


def load_credit_g() -> tuple[pd.DataFrame, pd.Series]:
    data = fetch_openml("credit-g", version=1, as_frame=True)
    X = data.data
    y = (data.target == "good").astype(int)
    return X, y


def split(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X, y,
        test_size=settings.test_size,
        random_state=settings.random_seed,
        stratify=y,
    )


def simulate_class_drift(
    X: pd.DataFrame,
    y: pd.Series,
    target_good_ratio: float | None = None,
    feature_shift: float = 5.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Имитирует дрейф:
    - меняет распределение классов (передискретизация good);
    - сдвигает несколько числовых признаков, чтобы Evidently зафиксировал feature drift.
    """
    ratio = target_good_ratio if target_good_ratio is not None else settings.drift_good_ratio
    rng = np.random.default_rng(settings.random_seed)

    good_idx = y[y == 1].index
    bad_idx = y[y == 0].index
    n_total = len(y)
    n_good = int(n_total * ratio)
    n_bad = n_total - n_good

    idx = np.concatenate([
        rng.choice(good_idx, size=n_good, replace=True),
        rng.choice(bad_idx, size=n_bad, replace=True),
    ])
    rng.shuffle(idx)

    X_drift = X.loc[idx].reset_index(drop=True).copy()
    y_drift = y.loc[idx].reset_index(drop=True).copy()

    # Сдвигаем несколько числовых признаков — гарантирует dataset_drift=True
    numeric_cols = ["credit_amount", "duration", "age", "installment_commitment"]
    for c in numeric_cols:
        if c in X_drift.columns:
            X_drift[c] = X_drift[c] * feature_shift

    return X_drift, y_drift