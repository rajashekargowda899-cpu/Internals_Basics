# GPUForge MLOps CIE — 1BM23AI042

**Course:** MLOps (24AM6AEMLO) | **Date:** 04 May 2026

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run in Order

### Task 1 — Train & Track (MLflow)
```bash
python src/train.py
```
Output: `results/step1_tracking.json`, `models/best_model.pkl`

### Task 2 — Serve via FastAPI
Open **Terminal 1** and keep it running:
```bash
python src/api.py
```
Output: `results/step2_serving.json` (generated on startup)
API runs at: http://localhost:8500
Docs at: http://localhost:8500/docs

### Task 3 — Simulate Traffic & Monitor Drift
Open **Terminal 2** (while api.py is still running in Terminal 1):
```bash
python src/simulate_traffic.py
python src/monitor.py
```
Output: `logs/predictions.jsonl`, `results/step3_monitoring.json`

### Task 4 — Retrain & Promote
```bash
python src/retrain.py
```
Output: `results/step4_retraining.json`

## Results
| File | Task |
|------|------|
| results/step1_tracking.json | Model comparison |
| results/step2_serving.json  | API serving proof |
| results/step3_monitoring.json | Drift detection |
| results/step4_retraining.json | Retraining decision |
