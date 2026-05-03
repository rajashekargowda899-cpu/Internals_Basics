"""
Task 3 — Simulate Traffic
Sends 40 normal requests then 10 drifted requests to the API.
Run AFTER api.py is running in another terminal.
"""

import random
import requests
import time

API_URL = "http://localhost:8500/estimate"

# Normal ranges (from training data)
NORMAL_RANGES = {
    "gpu_memory_gb":         (8,   80),
    "batch_size":            (8,   256),
    "model_params_millions": (10,  2000),
    "queue_depth":           (1,   10),
}

# Drifted ranges (LLM surge — new_data.csv ranges)
DRIFT_RANGES = {
    "gpu_memory_gb":         (56,  80),
    "batch_size":            (128, 256),
    "model_params_millions": (3500, 7000),
    "queue_depth":           (14,  20),
}

random.seed(42)


def send_request(ranges: dict, label: str, idx: int):
    payload = {
        "gpu_memory_gb":         round(random.uniform(*ranges["gpu_memory_gb"]), 1),
        "batch_size":            random.choice([8, 16, 32, 64, 128, 256]),
        "model_params_millions": round(random.uniform(*ranges["model_params_millions"]), 0),
        "queue_depth":           random.randint(*ranges["queue_depth"]),
    }
    # Clamp batch_size to valid range
    payload["batch_size"] = max(ranges["batch_size"][0],
                                min(ranges["batch_size"][1], payload["batch_size"]))
    try:
        resp = requests.post(API_URL, json=payload, timeout=5)
        pred = resp.json().get("prediction", "ERR")
        print(f"  [{label} #{idx:02d}] {payload} → {pred} min")
    except Exception as e:
        print(f"  [{label} #{idx:02d}] ERROR: {e}")
    time.sleep(0.05)


def main():
    print("=" * 55)
    print("  Task 3: Simulating Traffic")
    print("=" * 55)

    print("\n  Sending 40 NORMAL requests...")
    for i in range(1, 41):
        send_request(NORMAL_RANGES, "NORMAL", i)

    print("\n  Sending 10 DRIFTED requests...")
    for i in range(1, 11):
        send_request(DRIFT_RANGES, "DRIFT", i)

    print("\n  Traffic simulation complete.")
    print("  Now run: python src/monitor.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
