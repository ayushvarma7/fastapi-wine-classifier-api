import json

import joblib
import numpy as np

from config import MODEL_DIR

MODEL_FILENAME = "wine_model.pkl"
METADATA_FILENAME = "model_metadata.json"


def load_artifacts(model_dir=MODEL_DIR):
    """
    Load the trained model and its metadata from the model folder.
    Returns:
        (model, metadata) tuple.
    Raises:
        FileNotFoundError: If train.py has not accepted a model yet.
    """
    model_path = model_dir / MODEL_FILENAME
    metadata_path = model_dir / METADATA_FILENAME
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Model files not found in {model_dir}. Run `python train.py` from src/ first."
        )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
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
