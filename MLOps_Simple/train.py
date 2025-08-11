import json
from datetime import datetime
import joblib
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn


def train(output_dir: Path | None = None) -> None:
    """Train a simple RandomForestClassifier on the Iris dataset, save versioned model & metrics.

    Parameters
    ----------
    output_dir: Optional custom directory to place the run artefacts. If None, a timestamped
        folder inside `models/` is created automatically.
    """
    # Load dataset
    data = load_iris()
    X, y = data.data, data.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Determine output directory
    base_dir = Path(__file__).resolve().parent
    models_root = base_dir / "models"
    models_root.mkdir(exist_ok=True)

    if output_dir is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        run_dir = models_root / timestamp
    else:
        run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Persist model
    model_path = run_dir / "model.joblib"
    joblib.dump(clf, model_path)

    # Persist metrics
    metrics = {
        "accuracy": acc,
        "timestamp": datetime.utcnow().isoformat(),
        "run_dir": str(run_dir.relative_to(base_dir)),
        "model_path": str(model_path.relative_to(base_dir)),
        "params": clf.get_params(),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # (Optional) update top-level pointer for latest model
    latest_path = base_dir / "model.joblib"
    try:
        if latest_path.exists() or latest_path.is_symlink():
            latest_path.unlink()
        latest_path.symlink_to(model_path)
    except (OSError, NotImplementedError):
        # Fall back to copy if symlinks are not permitted
        import shutil
        shutil.copy2(model_path, latest_path)

    # Start MLflow run
    mlflow.set_tracking_uri(str(base_dir / "mlruns"))
    mlflow.set_experiment("iris-classifier")
    with mlflow.start_run() as run:
        mlflow.log_params(clf.get_params())
        mlflow.log_metric("accuracy", acc)
        # Log model artifact
        mlflow.sklearn.log_model(clf, "model")
        # Log custom artifact directory (metrics + model path)
        mlflow.log_artifacts(run_dir, artifact_path="run_artifacts")

        print(f"MLflow run completed: {run.info.run_id}")

    print(f"Model saved to {model_path} (accuracy={acc:.4f})")


if __name__ == "__main__":
    train() 