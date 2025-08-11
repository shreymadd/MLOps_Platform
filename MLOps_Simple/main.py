from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
import mlflow

app = FastAPI(title="Iris Classifier API")

# Enable CORS for all origins so frontend can call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path to the saved model
MODELS_DIR = Path(__file__).resolve().parent / "models"


def _get_all_runs() -> List[Path]:
    """Return sorted list of run directories (newest last)."""
    if not MODELS_DIR.exists():
        return []
    return sorted([p for p in MODELS_DIR.iterdir() if p.is_dir()])


def _latest_model_path() -> Path:
    runs = _get_all_runs()
    if runs:
        return runs[-1] / "model.joblib"
    # fallback to legacy path
    return Path(__file__).resolve().parent / "model.joblib"

MODEL_PATH = _latest_model_path()

if not MODEL_PATH.exists():
    raise RuntimeError("No trained model found. Run 'python train.py' first.")

# Load the model once at startup
model = joblib.load(MODEL_PATH)

# Class names for the Iris dataset (index corresponds to model output)
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

# Directory containing frontend static files
STATIC_DIR = Path(__file__).resolve().parent / "static"


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""

    instances: List[List[float]]


class PredictionResponse(BaseModel):
    """Response containing predictions, labels, and probabilities."""

    predictions: List[int]
    labels: List[str]
    probabilities: List[List[float]]


class ModelInfo(BaseModel):
    id: str  # directory name
    accuracy: float
    timestamp: str


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Return model predictions for the provided instances."""
    try:
        X = np.asarray(request.instances)
        preds = model.predict(X)
        probas = model.predict_proba(X)
        labels = [CLASS_NAMES[i] for i in preds]
        return PredictionResponse(
            predictions=preds.tolist(),
            labels=labels,
            probabilities=probas.tolist(),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

# Serve the HTML frontend
@app.get("/", include_in_schema=False)
async def root():
    """Return the main HTML page for the app."""
    return FileResponse(STATIC_DIR / "index.html")

# Mount static directory to serve JS/CSS
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """Return metadata of all stored model runs."""
    runs = _get_all_runs()
    infos: List[ModelInfo] = []
    for run_dir in runs:
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open() as f:
                m = json.load(f)
            infos.append(
                ModelInfo(id=run_dir.name, accuracy=m.get("accuracy", 0.0), timestamp=m.get("timestamp", ""))
            )
    return infos


class CompareResponse(BaseModel):
    run1: str
    run2: str
    accuracy_diff: float


@app.get("/compare", response_model=CompareResponse)
async def compare_models(run1: str, run2: str):
    """Compare two runs by accuracy."""
    p1 = MODELS_DIR / run1 / "metrics.json"
    p2 = MODELS_DIR / run2 / "metrics.json"
    if not p1.exists() or not p2.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found for one of the runs")
    m1 = json.loads(p1.read_text())
    m2 = json.loads(p2.read_text())
    acc_diff = m1.get("accuracy", 0.0) - m2.get("accuracy", 0.0)
    return CompareResponse(run1=run1, run2=run2, accuracy_diff=acc_diff)

mlflow.set_tracking_uri(str(Path(__file__).resolve().parent / "mlruns"))

class MLflowRun(BaseModel):
    run_id: str
    accuracy: float
    start_time: int


@app.get("/mlflow_runs", response_model=List[MLflowRun])
async def list_mlflow_runs():
    """List MLflow runs for iris-classifier experiment."""
    try:
        exp = mlflow.get_experiment_by_name("iris-classifier")
        if exp is None:
            return []
        runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
        runs = []
        for _, row in runs_df.iterrows():
            runs.append(
                MLflowRun(
                    run_id=row["run_id"],
                    accuracy=row.get("metrics.accuracy", 0.0),
                    start_time=int(row["start_time"]),
                )
            )
        # sort by start_time
        runs.sort(key=lambda r: r.start_time)
        return runs
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) 