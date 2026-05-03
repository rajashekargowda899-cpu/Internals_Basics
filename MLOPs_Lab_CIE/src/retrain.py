"""
Task 4 — Retraining Pipeline
Combines training_data.csv + new_data.csv, retrains best model type,
compares RMSE vs Task 1 champion, promotes if improvement >= 0.5.
Saves results/step4_retraining.json
"""

import os
import json
import math
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH      = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_DATA_PATH   = os.path.join(BASE_DIR, "data", "new_data.csv")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
META_PATH       = os.path.join(MODEL_DIR, "model_meta.json")
STEP1_PATH      = os.path.join(BASE_DIR, "results", "step1_tracking.json")
RESULT_DIR      = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

FEATURES             = ["gpu_memory_gb", "batch_size", "model_params_millions", "queue_depth"]
TARGET               = "job_completion_min"
MIN_IMPROVEMENT      = 0.5


def get_model(name: str):
    if name == "Ridge":
        return Ridge(alpha=1.0)
    return GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    )


def rmse(model, X, y):
    preds = model.predict(X)
    return float(math.sqrt(mean_squared_error(y, preds)))


def main():
    print("=" * 55)
    print("  Task 4: Retraining Pipeline")
    print("=" * 55)

    # Load datasets
    train_df   = pd.read_csv(TRAIN_PATH)
    new_df     = pd.read_csv(NEW_DATA_PATH)
    combined   = pd.concat([train_df, new_df], ignore_index=True)

    orig_rows     = len(train_df)
    new_rows      = len(new_df)
    combined_rows = len(combined)

    print(f"\n  Original rows : {orig_rows}")
    print(f"  New rows      : {new_rows}")
    print(f"  Combined rows : {combined_rows}")

    # Load best model name from Task 1
    with open(META_PATH) as f:
        meta = json.load(f)
    best_model_name = meta["best_model"]
    print(f"\n  Champion model type: {best_model_name}")

    # Load champion RMSE from step1_tracking.json
    with open(STEP1_PATH) as f:
        step1 = json.load(f)
    champion_rmse = next(
        m["rmse"] for m in step1["models"] if m["name"] == best_model_name
    )
    print(f"  Champion RMSE (Task 1): {champion_rmse:.4f}")

    # Use the SAME test split from original training data for fair comparison
    X_orig  = train_df[FEATURES]
    y_orig  = train_df[TARGET]
    _, X_test, _, y_test = train_test_split(
        X_orig, y_orig, test_size=0.2, random_state=42
    )

    # Retrain on combined data
    X_combined = combined[FEATURES]
    y_combined = combined[TARGET]
    retrained_model = get_model(best_model_name)
    retrained_model.fit(X_combined, y_combined)

    retrained_rmse = rmse(retrained_model, X_test, y_test)
    improvement    = round(champion_rmse - retrained_rmse, 4)

    print(f"  Retrained RMSE        : {retrained_rmse:.4f}")
    print(f"  Improvement           : {improvement:.4f} (threshold: {MIN_IMPROVEMENT})")

    # Promotion decision
    if improvement >= MIN_IMPROVEMENT:
        action = "promoted"
        joblib.dump(retrained_model, os.path.join(MODEL_DIR, "best_model.pkl"))
        meta["best_model"] = best_model_name
        with open(META_PATH, "w") as f:
            json.dump(meta, f)
        print(f"\n  ✅ Model PROMOTED — new model saved.")
    else:
        action = "kept_champion"
        print(f"\n  ⚠️  Champion kept — improvement below threshold.")

    # Save step4_retraining.json
    output = {
        "original_data_rows":      orig_rows,
        "new_data_rows":           new_rows,
        "combined_data_rows":      combined_rows,
        "champion_rmse":           round(champion_rmse,    4),
        "retrained_rmse":          round(retrained_rmse,   4),
        "improvement":             improvement,
        "min_improvement_threshold": MIN_IMPROVEMENT,
        "action":                  action,
        "comparison_metric":       "rmse",
    }
    out_path = os.path.join(RESULT_DIR, "step4_retraining.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"  Results → results/step4_retraining.json")
    print(f"  Action: {action.upper()}")
    print("=" * 55)


if __name__ == "__main__":
    main()
