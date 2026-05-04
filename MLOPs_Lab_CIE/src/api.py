"""
Task 4 — FastAPI Serving
POST /estimate  — predict engagement_score
GET  /ping      — health check
Runs on port 8080
"""

import os
import json
import joblib
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
META_PATH  = os.path.join(BASE_DIR, "models", "model_meta.json")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)
MODEL_NAME = meta.get("best_model", "GradientBoosting")

app = FastAPI(title="BuzzMetric Engagement API")


class PostFeatures(BaseModel):
    followers_count: float = Field(..., ge=100,  le=100000)
    post_hour:       float = Field(..., ge=0,    le=23)
    has_media:       float = Field(..., ge=0,    le=1)
    content_length:  float = Field(..., ge=10,   le=500)


@app.get("/ping")
def ping():
    return {"status": "running", "model": MODEL_NAME, "version": "1.0"}


@app.post("/estimate")
def estimate(post: PostFeatures):
    features = [[
        post.followers_count,
        post.post_hour,
        post.has_media,
        post.content_length,
    ]]
    prediction = float(model.predict(features)[0])
    return {"prediction": round(prediction, 4)}


def save_step4_result():
    test_input = [[57374, 14, 1, 288]]
    pred = float(model.predict(test_input)[0])
    result = {
        "health_endpoint":  "/ping",
        "predict_endpoint": "/estimate",
        "port":             8080,
        "health_response":  {"status": "running", "model": MODEL_NAME, "version": "1.0"},
        "test_input": {
            "followers_count": 57374,
            "post_hour":       14,
            "has_media":       1,
            "content_length":  288,
        },
        "prediction": round(pred, 4),
    }
    with open(os.path.join(RESULT_DIR, "step4_s4.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Test prediction: {round(pred, 4)}")
    print("  Saved → results/step4_s4.json")


if __name__ == "__main__":
    save_step4_result()
    print("  Starting API on http://localhost:8080")
    print("  Docs at http://localhost:8080/docs")
    uvicorn.run("api:app", host="0.0.0.0", port=8080, reload=False)
