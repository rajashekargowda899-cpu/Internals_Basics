"""
Task 3 — CLI Predictor (used inside Docker)
Usage:
  python predict_cli.py --followers_count 57374 --post_hour 14 --has_media 1 --content_length 288
"""

import os
import json
import argparse
import joblib

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pkl")


def main():
    parser = argparse.ArgumentParser(description="BuzzMetric Engagement Score Predictor")
    parser.add_argument("--followers_count",  type=float, required=True)
    parser.add_argument("--post_hour",        type=float, required=True)
    parser.add_argument("--has_media",        type=float, required=True)
    parser.add_argument("--content_length",   type=float, required=True)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)

    features = [[
        args.followers_count,
        args.post_hour,
        args.has_media,
        args.content_length,
    ]]
    prediction = float(model.predict(features)[0])

    result = {
        "input": {
            "followers_count":  args.followers_count,
            "post_hour":        args.post_hour,
            "has_media":        args.has_media,
            "content_length":   args.content_length,
        },
        "prediction": round(prediction, 4),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
