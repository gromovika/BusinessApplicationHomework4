"""Загрузка и подготовка датасета credit-g."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    """Контейнер с обучающей и тестовой выборками."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cat_features: list[str]


def load_credit_g(test_size: float = 0.3, random_state: int = 42) -> Dataset:
    """Загружает credit-g и делит на train/test со стратификацией.

    Целевая переменная: good=1, bad=0.
    Категориальные признаки определяются автоматически по dtype.
    """
    data = fetch_openml("credit-g", version=1, as_frame=True)
    X: pd.DataFrame = data.data
    y: pd.Series = (data.target == "good").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    cat_features = X.select_dtypes(include=["category", "object"]).columns.tolist()

    return Dataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cat_features=cat_features,
    )
