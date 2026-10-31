import json

from train import run_training


def test_quality_gate_accepts_and_versions(tmp_path):
    first = run_training(threshold=0.9, model_dir=tmp_path)
    assert first["accepted"] and first["version"] == 1
    second = run_training(threshold=0.9, model_dir=tmp_path)
    assert second["version"] == 2

    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["version"] == 2
    assert metadata["quality_gate"] == {"metric": "cv_accuracy", "threshold": 0.9, "passed": True}


def test_quality_gate_rejects_and_keeps_served_model(tmp_path):
    run_training(threshold=0.9, model_dir=tmp_path)
    before = (tmp_path / "wine_model.pkl").read_bytes()

    # A single depth-1 tree is far too weak to pass
    result = run_training(threshold=0.9, n_estimators=1, max_depth=1, model_dir=tmp_path)
    assert not result["accepted"]
    assert (tmp_path / "wine_model.pkl").read_bytes() == before
    rejected = json.loads((tmp_path / "last_rejected.json").read_text())
    assert rejected["quality_gate"]["passed"] is False
