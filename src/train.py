"""Обучение CatBoost."""
from catboost import CatBoostClassifier
import pandas as pd
from sklearn.metrics import f1_score

from src.config import settings


def get_cat_features(X: pd.DataFrame) -> list[str]:
    return X.select_dtypes(include=["category", "object"]).columns.tolist()


def train_model(
    X_train: pd.DataFrame,
    y_train,
    cat_features: list[str],
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        cat_features=cat_features,
        verbose=0,
        random_seed=settings.random_seed,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model: CatBoostClassifier, X, y) -> float:
    pred = model.predict(X)
    return float(f1_score(y, pred))