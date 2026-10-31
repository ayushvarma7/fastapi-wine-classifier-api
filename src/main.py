import time
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from data import CLASS_NAMES, FEATURE_NAMES, load_data
from predict import load_artifacts, predict_data

MAX_BATCH_SIZE = 100


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model once when the server starts, instead of on every request.
    If the model files are missing the server still starts, and the prediction
    endpoints return 503 until train.py is run and the server is restarted.
    """
    try:
        app.state.model, app.state.metadata = load_artifacts()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        app.state.model, app.state.metadata = None, None
    yield


app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Serves a Random Forest model trained on the sklearn Wine dataset.",
    version="1.0.0",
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
            detail="Model not loaded. Run `python train.py` in src/ and restart the server.",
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
    feature_ranges = request.app.state.metadata["feature_ranges"]
    try:
        y_pred, y_proba = predict_data(model, rows)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return [
        WineResponse(
            response=int(label),
            cultivar=CLASS_NAMES[label],
            confidence=round(float(proba[label]), 4),
            probabilities={name: round(float(p), 4) for name, p in zip(CLASS_NAMES, proba)},
            warnings=range_warnings(row, feature_ranges),
        )
        for row, label, proba in zip(rows, y_pred, y_proba)
    ]


@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping(request: Request):
    """Health check. Also reports whether the model is loaded."""
    return {"status": "healthy", "model_loaded": request.app.state.model is not None}


@app.post("/predict", response_model=WineResponse)
async def predict_wine(request: Request, wine_features: WineData):
    """
    Predict the cultivar of one wine sample.

    Returns the class id, class name, the confidence of the prediction,
    the probability of each class, and warnings for any feature outside the training range.
    """
    return build_responses(request, [wine_features.to_row()])[0]


@app.post("/predict/batch", response_model=WineBatchResponse)
async def predict_wine_batch(request: Request, batch: WineBatchRequest):
    """
    Predict the cultivar of up to 100 wine samples in one request.
    The model runs once on all rows, which is faster than one /predict call per sample.
    """
    predictions = build_responses(request, [sample.to_row() for sample in batch.samples])
    return WineBatchResponse(count=len(predictions), predictions=predictions)


@app.get("/model/info")
async def model_info(request: Request):
    """Return the model type, hyperparameters, test metrics and feature importances."""
    get_model(request)
    metadata = request.app.state.metadata
    return {key: value for key, value in metadata.items() if key != "feature_ranges"}


@app.get("/example/{class_id}", response_model=WineData)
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
