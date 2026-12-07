"""Метрики fairness по признаку пола (personal_status в credit-g)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class FairnessResult:
    """Результат оценки fairness."""

    demographic_parity_diff: float
    equalized_odds_diff: float
    f1_by_group: dict[str, float]


def extract_sex(X: pd.DataFrame) -> pd.Series:
    """Извлекает пол из personal_status.

    Значения personal_status в credit-g имеют вид
    'male single', 'female div/dep/mar' и т.п.
    """
    status = X["personal_status"].astype(str)
    return status.str.contains("female").map({True: "female", False: "male"})


def compute_fairness(
    X: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series,
) -> FairnessResult:
    """Считает DPD, EOD и F1 по группам male/female."""
    sex = extract_sex(X)

    dpd = float(
        demographic_parity_difference(
            y_true=y_true, y_pred=y_pred, sensitive_features=sex
        )
    )
    eod = float(
        equalized_odds_difference(
            y_true=y_true, y_pred=y_pred, sensitive_features=sex
        )
    )

    f1_by_group: dict[str, float] = {}
    for group in ("male", "female"):
        mask = sex == group
        if mask.sum() > 0:
            f1_by_group[group] = float(
                f1_score(y_true[mask], y_pred[mask], zero_division=0)
            )
        else:
            f1_by_group[group] = 0.0

    return FairnessResult(
        demographic_parity_diff=dpd,
        equalized_odds_diff=eod,
        f1_by_group=f1_by_group,
    )
