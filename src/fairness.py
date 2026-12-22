"""Fairness по признаку пола."""
import pandas as pd
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings(
    "ignore",
    message="DataFrameGroupBy.apply operated on the grouping columns",
    category=FutureWarning,
)


def get_sex_series(X: pd.DataFrame) -> pd.Series:
    """Извлекает пол из колонки personal_status."""
    col = "personal_status"
    if col not in X.columns:
        # fallback: ищем колонку с 'sex' или 'status' в имени
        candidates = [c for c in X.columns if "sex" in c.lower() or "status" in c.lower()]
        if not candidates:
            raise KeyError(f"Колонка пола не найдена. Колонки: {X.columns.tolist()}")
        col = candidates[0]

    # В credit-g значения вида: 'male : single', 'female : divorced/seperated/married' и т.д.
    return X[col].astype(str).str.contains("female", case=False, na=False).map(
        {True: "female", False: "male"}
    )


def compute_fairness(y_true, y_pred, sex: pd.Series) -> dict:
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=sex)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=sex)

    per_group = {}
    for g in ["male", "female"]:
        mask = sex == g
        per_group[g] = float(f1_score(y_true[mask], y_pred[mask])) if mask.any() else 0.0

    return {
        "dpd": float(dpd),
        "eod": float(eod),
        "f1_by_group": per_group,
    }