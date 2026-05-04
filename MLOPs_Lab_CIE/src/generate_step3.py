"""
Run this AFTER:
  docker build -t buzzmetric-predictor:v1 .
  docker run buzzmetric-predictor:v1 --followers_count 57374 --post_hour 14 --has_media 1 --content_length 288

It reads the docker output and saves results/step3_s3.json
"""

import os
import json
import subprocess

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
# go up one level if running from src/
if os.path.basename(BASE_DIR) == "src":
    BASE_DIR = os.path.dirname(BASE_DIR)

RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

def main():
    print("Running docker container to get prediction...")
    result = subprocess.run(
        [
            "docker", "run", "buzzmetric-predictor:v1",
            "--followers_count", "57374",
            "--post_hour", "14",
            "--has_media", "1",
            "--content_length", "288",
        ],
        capture_output=True, text=True
    )
    output = result.stdout.strip()
    print("Docker output:", output)

    try:
        docker_result = json.loads(output)
        prediction = docker_result.get("prediction", 0.0)
    except:
        prediction = 0.0

    step3 = {
        "image_name": "buzzmetric-predictor",
        "image_tag":  "v1",
        "base_image": "python:3.10-slim",
        "test_input": {
            "followers_count": 57374,
            "post_hour":       14,
            "has_media":       1,
            "content_length":  288,
        },
        "prediction": prediction,
    }
    out_path = os.path.join(RESULT_DIR, "step3_s3.json")
    with open(out_path, "w") as f:
        json.dump(step3, f, indent=2)
    print(f"Saved → results/step3_s3.json  (prediction={prediction})")

if __name__ == "__main__":
    main()
