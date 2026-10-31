import json
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def load_artifacts():
    """
    Load the trained model and its metadata from the model/ folder.
    Returns:
        (model, metadata) tuple.
    Raises:
        FileNotFoundError: If train.py has not been run yet.
    """
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model files not found in {MODEL_DIR}. Run `python train.py` from src/ first."
        )
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return model, metadata


def predict_data(model, X):
    """
    Predict class labels and class probabilities for the input data.
    Args:
        model: A fitted classifier with predict_proba.
        X (list or numpy.ndarray): Rows of 13 Wine features.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
        y_proba (numpy.ndarray): Probability of each class, one row per input.
    """
    X = np.asarray(X, dtype=float)
    y_proba = model.predict_proba(X)
    y_pred = y_proba.argmax(axis=1)
    return y_pred, y_proba
