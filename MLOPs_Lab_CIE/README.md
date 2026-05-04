# BuzzMetric MLOps CIE — 1BM23AI141

**Course:** MLOps (24AM6AEMLO) | **Date:** 04 May 2026

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run in Order

### Task 1 — Train & Track
```bash
python src/train.py
```
Output: `results/step1_s1.json`, `models/best_model.pkl`

### Task 2 — Hyperparameter Tuning
```bash
python src/tune.py
```
Output: `results/step2_s2.json`

### Task 3 — Docker Packaging
```bash
docker build -t buzzmetric-predictor:v1 .
docker run buzzmetric-predictor:v1 --followers_count 57374 --post_hour 14 --has_media 1 --content_length 288
```
Output: `results/step3_s3.json` (generated after docker run, see README)

### Task 4 — FastAPI Serving
```bash
python src/api.py
```
Output: `results/step4_s4.json` (generated on startup)
API: http://localhost:8080 | Docs: http://localhost:8080/docs
