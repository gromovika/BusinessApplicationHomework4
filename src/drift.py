"""Детекция дрейфа через Evidently >= 0.7."""
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def detect_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
) -> dict:
    report = Report(metrics=[DataDriftPreset(drift_share=0.2)])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    result = snapshot.dict()

    summary: dict = {"drifted_columns": [], "drift_share": 0.0, "dataset_drift": False}
    for m in result.get("metrics", []):
        name = m.get("metric_name", "")
        if "DriftedColumnsCount" in name:
            v = m.get("value", {})
            summary["drift_share"] = float(v.get("share", 0.0))
            summary["dataset_drift"] = summary["drift_share"] >= 0.2
        if "ValueDrift" in name:
            col = m.get("config", {}).get("column", "")
            summary["drifted_columns"].append(col)
    return summary