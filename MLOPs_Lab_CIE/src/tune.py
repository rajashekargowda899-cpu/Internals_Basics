"""
Task 2 — Hyperparameter Tuning
Grid search on GradientBoosting with 5-fold CV, nested MLflow runs.
Saves step2_s2.json
"""

import os
import json
import math
import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, make_scorer

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

FEATURES = ["followers_count", "post_hour", "has_media", "content_length"]
TARGET   = "engagement_score"

PARAM_GRID = {
    "n_estimators":  [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth":     [3, 5, 7],
}
N_FOLDS      = 5
PARENT_NAME  = "tuning-buzzmetric"
EXPERIMENT   = "buzzmetric-engagement-score"


def rmse_score(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))


def main():
    print("=" * 55)
    print("  Task 2: Hyperparameter Tuning")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURES]
    y  = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment(EXPERIMENT)

    total_trials = (
        len(PARAM_GRID["n_estimators"]) *
        len(PARAM_GRID["learning_rate"]) *
        len(PARAM_GRID["max_depth"])
    )
    print(f"  Total trials: {total_trials}")

    neg_rmse = make_scorer(lambda y, p: -rmse_score(y, p))

    with mlflow.start_run(run_name=PARENT_NAME) as parent_run:
        mlflow.set_tag("search_type", "grid")
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("total_trials", total_trials)

        # Grid search
        base_model = GradientBoostingRegressor(random_state=42)
        grid = GridSearchCV(
            base_model,
            PARAM_GRID,
            scoring=neg_rmse,
            cv=N_FOLDS,
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)

        # Log each trial as nested run
        for i, params in enumerate(grid.cv_results_["params"]):
            with mlflow.start_run(run_name=f"trial_{i+1}", nested=True):
                mlflow.log_params(params)
                score = -grid.cv_results_["mean_test_score"][i]
                mlflow.log_metric("cv_rmse", score)

        best_params = grid.best_params_
        best_model  = grid.best_estimator_

        # Evaluate on test set
        preds    = best_model.predict(X_test)
        best_mae = float(mean_absolute_error(y_test, preds))

        # CV MAE
        mae_scorer  = make_scorer(mean_absolute_error, greater_is_better=False)
        cv_mae_scores = cross_val_score(best_model, X_train, y_train,
                                        cv=N_FOLDS, scoring=mae_scorer)
        best_cv_mae = float(-cv_mae_scores.mean())

        mlflow.log_params(best_params)
        mlflow.log_metric("best_mae",    best_mae)
        mlflow.log_metric("best_cv_mae", best_cv_mae)
        mlflow.sklearn.log_model(best_model, "best_tuned_model")

    # Save best tuned model (overwrite)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump({"best_model": "GradientBoosting", "best_params": best_params}, f)

    print(f"  Best params: {best_params}")
    print(f"  Best MAE   : {best_mae:.4f}")
    print(f"  Best CV MAE: {best_cv_mae:.4f}")

    output = {
        "search_type":    "grid",
        "n_folds":        N_FOLDS,
        "total_trials":   total_trials,
        "best_params":    best_params,
        "best_mae":       round(best_mae,    4),
        "best_cv_mae":    round(best_cv_mae, 4),
        "parent_run_name": PARENT_NAME,
    }
    with open(os.path.join(RESULT_DIR, "step2_s2.json"), "w") as f:
        json.dump(output, f, indent=2)

    print("  Saved → results/step2_s2.json")
    print("  Task 2 complete ✓")


if __name__ == "__main__":
    main()
