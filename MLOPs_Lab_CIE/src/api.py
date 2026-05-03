"""
Task 2 — FastAPI Serving
POST /estimate  — predict job_completion_min
GET  /status    — health check
Runs on port 8500
Logs every prediction to logs/predictions.jsonl (Task 3 ready)
"""

import os
import json
import joblib
import datetime

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
META_PATH  = os.path.join(BASE_DIR, "models", "model_meta.json")
LOG_DIR    = os.path.join(BASE_DIR, "logs")
LOG_FILE   = os.path.join(LOG_DIR, "predictions.jsonl")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(LOG_DIR,    exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ── Load model ─────────────────────────────────────────────────────────────────
model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)
MODEL_NAME = meta["best_model"]

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="GPUForge Job Completion API")


class JobFeatures(BaseModel):
    gpu_memory_gb:         float = Field(..., ge=8,  le=80)
    batch_size:            float = Field(..., ge=8,  le=256)
    model_params_millions: float = Field(..., ge=10, le=7000)
    queue_depth:           float = Field(..., ge=1,  le=20)


@app.get("/status")
def status():
    return {"status": "running", "model": MODEL_NAME, "version": "1.0"}


@app.post("/estimate")
def estimate(job: JobFeatures):
    features = [[
        job.gpu_memory_gb,
        job.batch_size,
        job.model_params_millions,
        job.queue_depth,
    ]]
    prediction = float(model.predict(features)[0])

    # Log prediction (Task 3)
    log_entry = {
        "timestamp":  datetime.datetime.utcnow().isoformat(),
        "input":      job.dict(),
        "prediction": round(prediction, 4),
        "endpoint":   "/estimate",
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": round(prediction, 4)}


def save_step2_result(test_prediction: float):
    """Call this after running a test request to save step2_serving.json"""
    result = {
        "health_endpoint":  "/status",
        "predict_endpoint": "/estimate",
        "port":             8500,
        "health_response":  {"status": "running", "model": MODEL_NAME, "version": "1.0"},
        "test_input": {
            "gpu_memory_gb":         40,
            "batch_size":            64,
            "model_params_millions": 1500,
            "queue_depth":           8,
        },
        "prediction": test_prediction,
    }
    out_path = os.path.join(RESULT_DIR, "step2_serving.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results → results/step2_serving.json")


if __name__ == "__main__":
    # Generate step2_serving.json immediately using test input
    test_input = [[40, 64, 1500, 8]]
    test_pred  = float(model.predict(test_input)[0])
    save_step2_result(round(test_pred, 4))
    print(f"  Test prediction: {round(test_pred, 4)} minutes")
    print(f"  Starting API on http://localhost:8500 ...")
    print(f"  Docs at http://localhost:8500/docs")
    uvicorn.run("api:app", host="0.0.0.0", port=8500, reload=False)
