import os
from pathlib import Path

# Settings come from environment variables so they can change without editing code.
# Copy .env.example to .env and start uvicorn with --env-file ../.env to use them.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = Path(os.environ.get("MODEL_DIR", PROJECT_ROOT / "model"))
ACCURACY_THRESHOLD = float(os.environ.get("ACCURACY_THRESHOLD", "0.9"))
LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("LOW_CONFIDENCE_THRESHOLD", "0.6"))


def get_api_key():
    """Read the admin API key at request time, so tests can set it with monkeypatch."""
    return os.environ.get("API_KEY")
