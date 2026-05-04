"""
Task 1 — Experiment Tracking & Model Comparison
Trains Lasso and GradientBoosting, logs to MLflow, saves step1_s1.json
"""

import os
import json
import math
import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.linear_model import Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

EXPERIMENT_NAME = "buzzmetric-engagement-score"
FEATURES = ["followers_count", "post_hour", "has_media", "content_length"]
TARGET   = "engagement_score"


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    mae_  = float(mean_absolute_error(y_test, preds))
    rmse_ = float(math.sqrt(mean_squared_error(y_test, preds)))
    return {"mae": mae_, "rmse": rmse_}


def main():
    print("=" * 55)
    print("  Task 1: Experiment Tracking & Model Comparison")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURES]
    y  = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    mlflow.set_experiment(EXPERIMENT_NAME)

    models_config = {
        "Lasso": Lasso(alpha=1.0),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }

    results = []

    for name, model in models_config.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("domain", "social_media")

            if name == "Lasso":
                mlflow.log_param("alpha", 1.0)
            else:
                mlflow.log_param("n_estimators", 100)
                mlflow.log_param("learning_rate", 0.1)
                mlflow.log_param("max_depth", 3)
                mlflow.log_param("random_state", 42)

            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.log_metric("mae",  metrics["mae"])
            mlflow.log_metric("rmse", metrics["rmse"])
            mlflow.sklearn.log_model(model, name)

            print(f"\n  [{name}] MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f}")
            results.append({"name": name, **metrics, "model_obj": model})

    best = min(results, key=lambda x: x["rmse"])
    print(f"\n  Best: {best['name']} (RMSE={best['rmse']:.4f})")

    # Save best model
    joblib.dump(best["model_obj"], os.path.join(MODEL_DIR, "best_model.pkl"))
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump({"best_model": best["name"]}, f)

    output = {
        "experiment_name": EXPERIMENT_NAME,
        "models": [
            {"name": r["name"], "mae": round(r["mae"], 4), "rmse": round(r["rmse"], 4)}
            for r in results
        ],
        "best_model":       best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": round(best["rmse"], 4),
    }
    with open(os.path.join(RESULT_DIR, "step1_s1.json"), "w") as f:
        json.dump(output, f, indent=2)

    print("  Saved → results/step1_s1.json")
    print("  Task 1 complete ✓")


if __name__ == "__main__":
    main()
