"""Точка входа: data → train → drift → fairness → Prometheus."""
import signal
import sys
import time

from src.config import settings
from src.data import load_credit_g, simulate_class_drift, split
from src.drift import detect_drift
from src.fairness import compute_fairness, get_sex_series
from src.metrics import publish_f1, start_exporter
from src.train import evaluate, get_cat_features, train_model


def main() -> None:
    print("1. Загрузка credit-g...")
    X, y = load_credit_g()
    X_train, X_test, y_train, y_test = split(X, y)

    print("2. Обучение CatBoost...")
    cat_features = get_cat_features(X)
    model = train_model(X_train, y_train, cat_features)

    f1_ref = evaluate(model, X_test, y_test)
    print(f"   Baseline F1: {f1_ref:.4f}")

    print("3. Имитация дрейфа...")
    X_drift, y_drift = simulate_class_drift(X_test, y_test)
    f1_drift = evaluate(model, X_drift, y_drift)
    print(f"   Drifted F1: {f1_drift:.4f}")

    print("4. Детекция дрейфа (Evidently)...")
    ref_df = X_test.copy()
    ref_df["target"] = y_test.values
    ref_df["prediction"] = model.predict(X_test)
    cur_df = X_drift.copy()
    cur_df["target"] = y_drift.values
    cur_df["prediction"] = model.predict(X_drift)
    drift = detect_drift(ref_df, cur_df)
    print(f"   Dataset drift: {drift['dataset_drift']}, share: {drift['drift_share']:.2%}")
    print(f"   Drifted columns: {drift['drifted_columns']}")

    print("5. Fairness по полу...")
    sex = get_sex_series(X_test)
    y_pred_test = model.predict(X_test)
    fair = compute_fairness(y_test, y_pred_test, sex)
    print(f"   DPD={fair['dpd']:.4f}  EOD={fair['eod']:.4f}")
    print(f"   F1 by group: {fair['f1_by_group']}")

    print("6. Prometheus exporter...")
    _, gauge = start_exporter()
    publish_f1(gauge, "reference", "all", f1_ref)
    publish_f1(gauge, "drifted", "all", f1_drift)
    for g, val in fair["f1_by_group"].items():
        publish_f1(gauge, "reference", g, val)

    print(f"   Metrics on http://0.0.0.0:{settings.prometheus_port}/metrics")
    print("   Exporter активен. Ctrl+C для остановки.")

    # Держим процесс живым до сигнала остановки
    stop = {"flag": False}

    def _handle(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    try:
        while not stop["flag"]:
            time.sleep(1)
    except KeyboardInterrupt:
        pass

    print("Exporter остановлен.")
    sys.exit(0)


if __name__ == "__main__":
    main()