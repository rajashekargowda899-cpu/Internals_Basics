FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir pandas scikit-learn joblib

COPY models/best_model.pkl src/best_model.pkl
COPY src/predict_cli.py src/predict_cli.py

ENTRYPOINT ["python", "src/predict_cli.py"]
