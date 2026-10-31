import secrets
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from config import LOW_CONFIDENCE_THRESHOLD, get_api_key
from data import CLASS_NAMES, FEATURE_NAMES, load_data
from predict import load_artifacts, predict_data

MAX_BATCH_SIZE = 100


class PredictionStats:
    """
    In-memory counters for the predictions served since startup (exposed at GET /stats).
    A sudden change in the class mix, more low-confidence answers, or more
    out-of-range warnings are early signs that incoming data has drifted.
    """

    def __init__(self):
        self.started_at = time.time()
        self.total = 0
        self.per_class = {name: 0 for name in CLASS_NAMES}
        self.confidence_sum = 0.0
        self.low_confidence = 0
        self.with_warnings = 0

    def record(self, responses):
        for r in responses:
            self.total += 1
            self.per_class[r.cultivar] += 1
            self.confidence_sum += r.confidence
            self.low_confidence += r.confidence < LOW_CONFIDENCE_THRESHOLD
            self.with_warnings += bool(r.warnings)

    def summary(self):
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "total_predictions": self.total,
            "predictions_per_class": self.per_class,
            "average_confidence": round(self.confidence_sum / self.total, 4) if self.total else None,
            "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
            "low_confidence_predictions": self.low_confidence,
            "predictions_with_range_warnings": self.with_warnings,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model once when the server starts, instead of on every request.
    If the model files are missing the server still starts, and the prediction
    endpoints return 503 until train.py is run and the model is reloaded.
    """
    try:
        app.state.model, app.state.metadata = load_artifacts()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        app.state.model, app.state.metadata = None, None
    app.state.stats = PredictionStats()
    yield


tags_metadata = [
    {"name": "health", "description": "Service status"},
    {"name": "prediction", "description": "Predict the cultivar of wine samples"},
    {"name": "model", "description": "Inspect and reload the served model"},
    {"name": "monitoring", "description": "Statistics about served predictions"},
]

app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Serves a Random Forest model trained on the sklearn Wine dataset.",
    version="1.1.0",
    contact={"name": "Ayush Varma", "url": "https://github.com/ayushvarma7"},
    openapi_tags=tags_metadata,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add an X-Process-Time-Ms header to every response with the server-side latency."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


class WineData(BaseModel):
    """
    Pydantic BaseModel representing the 13 chemical measurements of a wine sample.
    Every value must be non-negative; FastAPI returns 422 otherwise.
    """
    alcohol: float = Field(..., ge=0, le=100, description="Alcohol (% vol)")
    malic_acid: float = Field(..., ge=0, description="Malic acid (g/L)")
    ash: float = Field(..., ge=0, description="Ash (g/L)")
    alcalinity_of_ash: float = Field(..., ge=0, description="Alcalinity of ash")
    magnesium: float = Field(..., ge=0, description="Magnesium (mg/L)")
    total_phenols: float = Field(..., ge=0, description="Total phenols")
    flavanoids: float = Field(..., ge=0, description="Flavanoids")
    nonflavanoid_phenols: float = Field(..., ge=0, description="Non-flavanoid phenols")
    proanthocyanins: float = Field(..., ge=0, description="Proanthocyanins")
    color_intensity: float = Field(..., ge=0, description="Color intensity")
    hue: float = Field(..., ge=0, description="Hue")
    od280_od315_of_diluted_wines: float = Field(..., ge=0, description="OD280/OD315 of diluted wines")
    proline: float = Field(..., ge=0, description="Proline (mg/L)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "alcalinity_of_ash": 11.2,
                "magnesium": 100.0, "total_phenols": 2.65, "flavanoids": 2.76,
                "nonflavanoid_phenols": 0.26, "proanthocyanins": 1.28, "color_intensity": 4.38,
                "hue": 1.05, "od280_od315_of_diluted_wines": 3.4, "proline": 1050.0,
            }
        }
    )

    def to_row(self) -> List[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class WineResponse(BaseModel):
    response: int = Field(..., description="Predicted class id (0, 1 or 2)")
    cultivar: str = Field(..., description="Predicted class name")
    confidence: float = Field(..., description="Probability of the predicted class")
    probabilities: Dict[str, float] = Field(..., description="Probability of every class")
    warnings: List[str] = Field(default_factory=list, description="Features outside the training range")
    model_version: int = Field(..., description="Version of the model that made the prediction")


class WineBatchRequest(BaseModel):
    samples: List[WineData] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class WineBatchResponse(BaseModel):
    count: int
    predictions: List[WineResponse]


def get_model(request: Request):
    """Return the loaded model, or raise 503 if train.py has not been run."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run `python train.py` in src/, then reload or restart the server.",
        )
    return model


def range_warnings(row: List[float], feature_ranges: Dict[str, List[float]]) -> List[str]:
    """List the features whose value is outside the min/max seen during training."""
    warnings = []
    for name, value in zip(FEATURE_NAMES, row):
        low, high = feature_ranges[name]
        if not low <= value <= high:
            warnings.append(f"{name}={value} is outside the training range [{low}, {high}]")
    return warnings


def build_responses(request: Request, rows: List[List[float]]) -> List[WineResponse]:
    model = get_model(request)
    metadata = request.app.state.metadata
    try:
        y_pred, y_proba = predict_data(model, rows)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    responses = [
        WineResponse(
            response=int(label),
            cultivar=CLASS_NAMES[label],
            confidence=round(float(proba[label]), 4),
            probabilities={name: round(float(p), 4) for name, p in zip(CLASS_NAMES, proba)},
            warnings=range_warnings(row, metadata["feature_ranges"]),
            model_version=metadata.get("version", 1),
        )
        for row, label, proba in zip(rows, y_pred, y_proba)
    ]
    request.app.state.stats.record(responses)
    return responses


@app.get("/", status_code=status.HTTP_200_OK, tags=["health"])
async def health_ping(request: Request):
    """Health check. Also reports whether the model is loaded and its version."""
    metadata = request.app.state.metadata
    return {
        "status": "healthy",
        "model_loaded": request.app.state.model is not None,
        "model_version": metadata.get("version") if metadata else None,
    }


@app.post("/predict", response_model=WineResponse, tags=["prediction"])
async def predict_wine(request: Request, wine_features: WineData):
    """
    Predict the cultivar of one wine sample.

    Returns the class id, class name, the confidence of the prediction,
    the probability of each class, and warnings for any feature outside the training range.
    """
    return build_responses(request, [wine_features.to_row()])[0]


@app.post("/predict/batch", response_model=WineBatchResponse, tags=["prediction"])
async def predict_wine_batch(request: Request, batch: WineBatchRequest):
    """
    Predict the cultivar of up to 100 wine samples in one request.
    The model runs once on all rows, which is faster than one /predict call per sample.
    """
    predictions = build_responses(request, [sample.to_row() for sample in batch.samples])
    return WineBatchResponse(count=len(predictions), predictions=predictions)


@app.get("/model/info", tags=["model"])
async def model_info(request: Request):
    """Return the model version, type, hyperparameters, metrics, quality gate result and feature importances."""
    get_model(request)
    metadata = request.app.state.metadata
    return {key: value for key, value in metadata.items() if key != "feature_ranges"}


@app.post(
    "/model/reload",
    tags=["model"],
    responses={
        401: {"description": "Invalid or missing X-API-Key"},
        403: {"description": "Reload disabled because API_KEY is not set"},
        503: {"description": "No model files found"},
    },
)
async def reload_model(request: Request, x_api_key: Optional[str] = Header(None)):
    """
    Reload the model files from disk without restarting the server, e.g. after
    train.py accepted a new version. Requires the X-API-Key header to match the
    API_KEY environment variable. Returns 403 if API_KEY is not configured,
    401 if the key is wrong, and 503 if no model files exist.
    """
    api_key = get_api_key()
    if not api_key:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Reload is disabled. Set API_KEY to enable it.")
    if not x_api_key or not secrets.compare_digest(x_api_key, api_key):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")

    old_metadata = request.app.state.metadata
    try:
        request.app.state.model, request.app.state.metadata = load_artifacts()
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    return {
        "reloaded": True,
        "previous_version": old_metadata.get("version") if old_metadata else None,
        "current_version": request.app.state.metadata.get("version"),
    }


@app.get("/stats", tags=["monitoring"])
async def prediction_stats(request: Request):
    """Counts of predictions served since startup, per class, with confidence and warning counts."""
    return request.app.state.stats.summary()


@app.get(
    "/example/{class_id}",
    response_model=WineData,
    tags=["prediction"],
    responses={404: {"description": "Class id does not exist"}},
)
async def example_sample(class_id: int):
    """
    Return a real sample of the given class from the dataset, ready to paste into /predict.
    Returns 404 for a class id that does not exist.
    """
    if class_id not in range(len(CLASS_NAMES)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Class {class_id} not found. Valid ids: 0 to {len(CLASS_NAMES) - 1}",
        )
    X, y = load_data()
    row = X[y == class_id][0]
    return WineData(**dict(zip(FEATURE_NAMES, row.tolist())))
