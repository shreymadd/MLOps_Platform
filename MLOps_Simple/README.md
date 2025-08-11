# NutriWise: Data‑Driven Meal Planner (Iris Demo)

A minimal, reproducible MLOps-style project using FastAPI + scikit‑learn to train and serve an Iris classifier. Includes versioned model artifacts, MLflow tracking, and a small static UI.

## Features
- Iris model training with `RandomForestClassifier` in `train.py`
- Versioned artifacts under `models/` plus `model.joblib` pointer to latest
- MLflow tracking in local `mlruns/` with metrics and artifacts
- FastAPI service in `main.py` with:
  - `POST /predict` for batch inference
  - `GET /models` to list saved runs
  - `GET /compare?run1=...&run2=...` to diff accuracies
  - `GET /mlflow_runs` to list MLflow runs
  - `GET /` serves a basic frontend from `static/`
- Dockerfile for containerized serving

## Quickstart (local)

Prereqs: Python 3.11+

```powershell
# Create and activate a virtual env (Windows PowerShell)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train a model (creates models/<timestamp>/ and updates model.joblib)
python train.py

# Run the API
uvicorn main:app --reload --port 8000
# Open http://localhost:8000 (UI) and http://localhost:8000/docs (OpenAPI)
```

### Example: calling /predict

Python example:
```python
import requests

payload = {"instances": [[5.1, 3.5, 1.4, 0.2], [6.7, 3.1, 4.7, 1.5]]}
r = requests.post("http://localhost:8000/predict", json=payload)
print(r.json())
```

Response shape:
```json
{
  "predictions": [0, 1],
  "labels": ["setosa", "versicolor"],
  "probabilities": [[...], [...]]
}
```

## MLflow Tracking

- Runs are recorded in `./mlruns` under experiment name `iris-classifier`.
- Launch the MLflow UI locally:

```powershell
mlflow ui --backend-store-uri ./mlruns --port 5000
# Open http://localhost:5000
```

## Docker

Build and run the API:
```powershell
# Build image
docker build -t nutriwise .

# Run container on port 8000
docker run --rm -p 8000:8000 nutriwise
# Open http://localhost:8000 and http://localhost:8000/docs
```

## Project Structure

```
MLOps_Simple/
├─ main.py               # FastAPI app (serves API + static UI)
├─ train.py              # Training script (saves models & metrics)
├─ requirements.txt      # Python dependencies
├─ Dockerfile            # Containerization
├─ models/               # Versioned model runs (generated)
├─ model.joblib          # Pointer/copy to latest model (generated)
├─ mlruns/               # Local MLflow tracking store (generated)
├─ static/               # Frontend assets
└─ venv/                 # Local virtual environment (ignored)
```

## API Reference (summary)
- `GET /` – serves `static/index.html`
- `POST /predict` – body: `{ "instances": [[f1, f2, f3, f4], ...] }`
- `GET /models` – returns run metadata from `models/`
- `GET /compare?run1=<id>&run2=<id>` – accuracy difference
- `GET /mlflow_runs` – runs from MLflow experiment `iris-classifier`

## License

This project is licensed under the MIT License. See `LICENSE` for details.
