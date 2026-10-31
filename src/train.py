import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score

from config import ACCURACY_THRESHOLD, MODEL_DIR
from data import CLASS_NAMES, FEATURE_NAMES, load_data, split_data
from predict import METADATA_FILENAME, MODEL_FILENAME

REJECTED_FILENAME = "last_rejected.json"


def fit_model(X_train, y_train, n_estimators=200, max_depth=6):
    """
    Train a Random Forest Classifier.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    Returns:
        RandomForestClassifier: The fitted model.
    """
    rf_classifier = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=12
    )
    rf_classifier.fit(X_train, y_train)
    return rf_classifier


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate the model with 5-fold cross-validation on the training set and on the test set.
    The test set has only 54 samples, so cv_accuracy is the more reliable number
    and is the one the quality gate checks.
    Returns:
        dict: cv_accuracy, test accuracy, macro F1 and a per-class report.
    """
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    y_pred = model.predict(X_test)
    return {
        "cv_accuracy": round(float(cv_scores.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "per_class": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }


def quality_gate(metrics, threshold):
    """
    Decide whether the new model is good enough to replace the served one.
    Returns:
        bool: True if cv_accuracy >= threshold.
    """
    print(f"Quality gate: cv_accuracy={metrics['cv_accuracy']} vs threshold={threshold}")
    return metrics["cv_accuracy"] >= threshold


def next_version(model_dir):
    """Return the version number for a newly accepted model (1 if none exists yet)."""
    metadata_path = model_dir / METADATA_FILENAME
    if not metadata_path.exists():
        return 1
    return json.loads(metadata_path.read_text()).get("version", 0) + 1


def save_model(model, metrics, X_train, threshold, model_dir):
    """
    Save the model and a metadata file that the API serves from GET /model/info.
    The metadata also stores the min/max of every feature in the training data,
    which the API uses to warn about inputs outside the range the model has seen.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    version = next_version(model_dir)
    joblib.dump(model, model_dir / MODEL_FILENAME)

    importances = sorted(
        zip(FEATURE_NAMES, model.feature_importances_), key=lambda pair: pair[1], reverse=True
    )
    metadata = {
        "version": version,
        "model_type": type(model).__name__,
        "params": {k: model.get_params()[k] for k in ("n_estimators", "max_depth", "random_state")},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "sklearn Wine (178 samples, 13 features, 3 cultivars)",
        "class_names": CLASS_NAMES,
        "metrics": {k: metrics[k] for k in ("cv_accuracy", "accuracy", "f1_macro")},
        "quality_gate": {"metric": "cv_accuracy", "threshold": threshold, "passed": True},
        "feature_importances": {name: round(float(v), 4) for name, v in importances},
        "feature_ranges": {
            name: [float(X_train[:, i].min()), float(X_train[:, i].max())]
            for i, name in enumerate(FEATURE_NAMES)
        },
    }
    (model_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
    return version


def save_rejection(model, metrics, threshold, model_dir):
    """Record why a model was rejected. The served model files are left untouched."""
    model_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "rejected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {k: model.get_params()[k] for k in ("n_estimators", "max_depth")},
        "metrics": {k: metrics[k] for k in ("cv_accuracy", "accuracy", "f1_macro")},
        "quality_gate": {"metric": "cv_accuracy", "threshold": threshold, "passed": False},
    }
    (model_dir / REJECTED_FILENAME).write_text(json.dumps(report, indent=2))


def run_training(threshold=ACCURACY_THRESHOLD, n_estimators=200, max_depth=6, model_dir=MODEL_DIR):
    """
    Full pipeline: load, split, train, evaluate, quality gate, then save or reject.
    Returns:
        dict: accepted (bool), version (int or None) and metrics.
    """
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train, n_estimators, max_depth)
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test)

    if quality_gate(metrics, threshold):
        version = save_model(model, metrics, X_train, threshold, model_dir)
        return {"accepted": True, "version": version, "metrics": metrics}
    save_rejection(model, metrics, threshold, model_dir)
    return {"accepted": False, "version": None, "metrics": metrics}


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Wine Random Forest with a quality gate.")
    parser.add_argument("--threshold", type=float, default=ACCURACY_THRESHOLD,
                        help="Minimum cv_accuracy to accept the model (default: ACCURACY_THRESHOLD or 0.9)")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees")
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum depth of each tree")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_training(args.threshold, args.n_estimators, args.max_depth)
    metrics = result["metrics"]

    print(f"CV accuracy: {metrics['cv_accuracy']}  |  Test accuracy: {metrics['accuracy']}"
          f"  |  Macro F1: {metrics['f1_macro']}")
    for name in CLASS_NAMES:
        report = metrics["per_class"][name]
        print(f"  {name}: precision={report['precision']:.3f} recall={report['recall']:.3f}")

    if result["accepted"]:
        print(f"ACCEPTED: saved model version {result['version']} to {MODEL_DIR / MODEL_FILENAME}")
    else:
        print(f"REJECTED: kept the current model; details in {MODEL_DIR / REJECTED_FILENAME}")
        sys.exit(1)
