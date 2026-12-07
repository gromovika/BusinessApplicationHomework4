"""Основной конвейер: обучение → дрейф → fairness → экспорт метрик."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict

from catboost import CatBoostClassifier
from dotenv import load_dotenv
from sklearn.metrics import f1_score

from src.data import load_credit_g
from src.drift import detect_drift, simulate_class_drift
from src.fairness import compute_fairness, extract_sex
from src.metrics import make_registry, publish_f1, start_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pipeline")


def train_model(dataset) -> CatBoostClassifier:
    """Обучает CatBoost с нативной поддержкой категориальных признаков."""
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        cat_features=dataset.cat_features,
        verbose=0,
        random_seed=42,
    )
    model.fit(dataset.X_train, dataset.y_train)
    logger.info("Модель обучена")
    return model


def main() -> None:
    load_dotenv()

    # 1. Данные и модель
    dataset = load_credit_g()
    model = train_model(dataset)

    # 2. Базовая оценка
    y_pred_ref = model.predict(dataset.X_test).ravel()
    f1_ref = f1_score(dataset.y_test, y_pred_ref, zero_division=0)
    logger.info("Baseline F1: %.4f", f1_ref)

    # 3. Имитация дрейфа классов
    X_drift, y_drift = simulate_class_drift(dataset.X_test, dataset.y_test)
    y_pred_drift = model.predict(X_drift).ravel()
    f1_drift = f1_score(y_drift, y_pred_drift, zero_division=0)
    logger.info("F1 на дрифтованных данных: %.4f", f1_drift)

    # 4. Обнаружение дрейфа
    ref_df = dataset.X_test.copy()
    ref_df["target"] = dataset.y_test.values
    ref_df["prediction"] = y_pred_ref

    cur_df = X_drift.copy()
    cur_df["target"] = y_drift.values
    cur_df["prediction"] = y_pred_drift

    drift = detect_drift(ref_df, cur_df)
    logger.info("Дрейф обнаружен: %s", drift.dataset_drift)
    logger.info("Доля дрейфующих колонок: %.2f", drift.drift_share)
    logger.info("Дрейфующие колонки: %s", drift.drifted_columns)

    # 5. Fairness по полу
    fairness = compute_fairness(dataset.X_test, dataset.y_test, y_pred_ref)
    logger.info("Fairness: %s", asdict(fairness))

    # 6. Экспорт в Prometheus
    registry, gauge = make_registry()
    sex_ref = extract_sex(dataset.X_test)
    sex_drift = extract_sex(X_drift)

    publish_f1(gauge, dataset.y_test, y_pred_ref, "reference", sex_ref)
    publish_f1(gauge, y_drift, y_pred_drift, "drifted", sex_drift)

    port = start_server(registry)
    logger.info("Метрики Prometheus доступны на :%d/metrics", port)

    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        logger.info("Остановка по Ctrl+C")


if __name__ == "__main__":
    main()
