import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from data import CLASS_NAMES, FEATURE_NAMES, load_data, split_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def fit_model(X_train, y_train):
    """
    Train a Random Forest Classifier.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    Returns:
        RandomForestClassifier: The fitted model.
    """
    rf_classifier = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=12)
    rf_classifier.fit(X_train, y_train)
    return rf_classifier


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model on the test set.
    Returns:
        dict: accuracy, macro F1 and a per-class report.
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "per_class": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
        ),
    }


def save_model(model, metrics, X_train):
    """
    Save the model and a metadata file that the API serves from GET /model/info.
    The metadata also stores the min/max of every feature in the training data,
    which the API uses to warn about inputs outside the range the model has seen.
    """
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    importances = sorted(
        zip(FEATURE_NAMES, model.feature_importances_), key=lambda pair: pair[1], reverse=True
    )
    metadata = {
        "model_type": type(model).__name__,
        "params": {k: model.get_params()[k] for k in ("n_estimators", "max_depth", "random_state")},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "sklearn Wine (178 samples, 13 features, 3 cultivars)",
        "class_names": CLASS_NAMES,
        "metrics": {"accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"]},
        "feature_importances": {name: round(float(v), 4) for name, v in importances},
        "feature_ranges": {
            name: [float(X_train[:, i].min()), float(X_train[:, i].max())]
            for i, name in enumerate(FEATURE_NAMES)
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    save_model(model, metrics, X_train)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Test accuracy: {metrics['accuracy']}  |  Macro F1: {metrics['f1_macro']}")
    for name in CLASS_NAMES:
        report = metrics["per_class"][name]
        print(f"  {name}: precision={report['precision']:.3f} recall={report['recall']:.3f}")
