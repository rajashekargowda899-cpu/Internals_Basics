"""
Task 3 — Drift Monitor
Reads logs/predictions.jsonl, compares live feature distributions
vs training data, raises ALERT if drift thresholds exceeded.
Saves results/step3_monitoring.json
"""

import os
import json
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.csv")
LOG_FILE   = os.path.join(BASE_DIR, "logs", "predictions.jsonl")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

THRESHOLDS = {
    "model_params_millions": 500,
    "queue_depth":           5,
}


def main():
    print("=" * 55)
    print("  Task 3: Drift Detection Monitor")
    print("=" * 55)

    # Load training data stats
    train_df = pd.read_csv(DATA_PATH)
    train_means = {
        "model_params_millions": float(train_df["model_params_millions"].mean()),
        "queue_depth":           float(train_df["queue_depth"].mean()),
    }
    print(f"\n  Training means:")
    for k, v in train_means.items():
        print(f"    {k}: {v:.2f}")

    # Load prediction logs
    if not os.path.exists(LOG_FILE):
        print("\n  ERROR: logs/predictions.jsonl not found.")
        print("  Run api.py first, then simulate_traffic.py")
        return

    records = []
    with open(LOG_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total_predictions = len(records)
    predictions_vals  = [r["prediction"] for r in records]
    mean_prediction   = float(np.mean(predictions_vals)) if predictions_vals else 0.0

    print(f"\n  Total predictions logged: {total_predictions}")
    print(f"  Mean prediction         : {mean_prediction:.4f} min")

    # Compute live means from logged inputs
    live_model_params = [r["input"]["model_params_millions"] for r in records]
    live_queue_depth  = [r["input"]["queue_depth"]           for r in records]

    live_means = {
        "model_params_millions": float(np.mean(live_model_params)),
        "queue_depth":           float(np.mean(live_queue_depth)),
    }
    print(f"\n  Live means:")
    for k, v in live_means.items():
        print(f"    {k}: {v:.2f}")

    # Drift detection
    alerts        = []
    drift_detected = False

    for feature, threshold in THRESHOLDS.items():
        train_mean = train_means[feature]
        live_mean  = live_means[feature]
        shift      = abs(live_mean - train_mean)
        status     = "ALERT" if shift > threshold else "OK"

        if status == "ALERT":
            drift_detected = True

        alert = {
            "feature":   feature,
            "train_mean": round(train_mean, 4),
            "live_mean":  round(live_mean,  4),
            "shift":      round(shift,      4),
            "threshold":  threshold,
            "status":     status,
        }
        alerts.append(alert)

        icon = "🚨" if status == "ALERT" else "✅"
        print(f"\n  {icon} {feature}")
        print(f"     Train mean : {train_mean:.2f}")
        print(f"     Live mean  : {live_mean:.2f}")
        print(f"     Shift      : {shift:.2f} (threshold: {threshold})")
        print(f"     Status     : {status}")

    # Save step3_monitoring.json
    output = {
        "total_predictions": total_predictions,
        "mean_prediction":   round(mean_prediction, 4),
        "drift_detected":    drift_detected,
        "alerts":            alerts,
    }
    out_path = os.path.join(RESULT_DIR, "step3_monitoring.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results → results/step3_monitoring.json")
    overall = "DRIFT DETECTED 🚨" if drift_detected else "No drift ✅"
    print(f"  Overall: {overall}")
    print("=" * 55)


if __name__ == "__main__":
    main()
