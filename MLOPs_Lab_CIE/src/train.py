"""
Task 1 — Experiment Tracking & Model Comparison
Trains Ridge and GradientBoosting, logs to MLflow, saves step1_tracking.json
"""

import os
import json
import math
import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

EXPERIMENT_NAME = "gpuforge-job-completion"
FEATURES = ["gpu_memory_gb", "batch_size", "model_params_millions", "queue_depth"]
TARGET   = "job_completion_min"


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    mae_  = float(mean_absolute_error(y_test, preds))
    rmse_ = float(math.sqrt(mean_squared_error(y_test, preds)))
    r2_   = float(r2_score(y_test, preds))
    mape_ = mape(y_test, preds)
    return {"mae": mae_, "rmse": rmse_, "r2": r2_, "mape": mape_}


def main():
    print("=" * 55)
    print("  Task 1: Experiment Tracking & Model Comparison")
    print("=" * 55)

    # Load data
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURES]
    y  = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # MLflow setup
    mlflow.set_experiment(EXPERIMENT_NAME)

    models_config = {
        "Ridge": Ridge(alpha=1.0),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }

    results = []

    for name, model in models_config.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("experiment_type", "baseline_comparison")

            # Log hyperparams
            if name == "Ridge":
                mlflow.log_param("alpha", 1.0)
            else:
                mlflow.log_param("n_estimators", 100)
                mlflow.log_param("learning_rate", 0.1)
                mlflow.log_param("max_depth", 3)
                mlflow.log_param("random_state", 42)

            # Train
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            # Log metrics
            mlflow.log_metric("mae",  metrics["mae"])
            mlflow.log_metric("rmse", metrics["rmse"])
            mlflow.log_metric("r2",   metrics["r2"])
            mlflow.log_metric("mape", metrics["mape"])

            # Log model
            mlflow.sklearn.log_model(model, name)

            print(f"\n  [{name}]")
            print(f"    MAE : {metrics['mae']:.4f}")
            print(f"    RMSE: {metrics['rmse']:.4f}")
            print(f"    R²  : {metrics['r2']:.4f}")
            print(f"    MAPE: {metrics['mape']:.4f}%")

            results.append({"name": name, **metrics, "model_obj": model})

    # Pick best by RMSE
    best = min(results, key=lambda x: x["rmse"])
    best_name = best["name"]
    print(f"\n  Best model: {best_name} (RMSE={best['rmse']:.4f})")

    # Save best model
    best_model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best["model_obj"], best_model_path)
    # Save best model name for other tasks
    meta = {"best_model": best_name}
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f)

    print(f"  Model saved → models/best_model.pkl")

    # Save step1_tracking.json
    output = {
        "experiment_name": EXPERIMENT_NAME,
        "models": [
            {
                "name": r["name"],
                "mae":  round(r["mae"],  4),
                "rmse": round(r["rmse"], 4),
                "r2":   round(r["r2"],   4),
                "mape": round(r["mape"], 4),
            }
            for r in results
        ],
        "best_model":        best_name,
        "best_metric_name":  "rmse",
        "best_metric_value": round(best["rmse"], 4),
    }

    out_path = os.path.join(RESULT_DIR, "step1_tracking.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"  Results → results/step1_tracking.json")
    print("\n  Task 1 complete ✓")
    print("=" * 55)


if __name__ == "__main__":
    main()
