# Wine Classifier API

A FastAPI service that serves a Random Forest model trained on the scikit-learn Wine dataset (178 samples, 13 chemical features, 3 cultivars). A new model is saved only if it passes a quality gate, and the running server can load it without a restart.

**Author:** Ayush Varma ([@ayushvarma7](https://github.com/ayushvarma7))
**Repository:** [github.com/ayushvarma7/fastapi-wine-classifier-api](https://github.com/ayushvarma7/fastapi-wine-classifier-api)

## Features

- **Quality gate:** a model is saved as the next version only if its 5-fold CV accuracy meets a threshold (default 0.9). Otherwise the served model is kept and the scores go to `model/last_rejected.json`.
- **Rich predictions:** class, confidence, per-class probabilities, model version, and warnings when an input is outside the training range.
- **Batch prediction:** 1 to 100 samples per request.
- **Hot reload:** `POST /model/reload` loads the latest accepted model, protected by an `X-API-Key` header.
- **Monitoring:** `/stats` counts predictions since startup, and every response has an `X-Process-Time-Ms` header.
- **Tests and CI:** 18 pytest tests and a GitHub Actions workflow.

## How it works

```mermaid
flowchart LR
    A[data.py<br/>load + split Wine] --> B[train.py<br/>Random Forest + 5-fold CV]
    B --> G{quality gate<br/>cv_accuracy >= threshold}
    G -->|pass| C[(model/wine_model.pkl<br/>model_metadata.json<br/>version N+1)]
    G -->|fail| R[(model/last_rejected.json<br/>served model unchanged)]
    C -->|loaded at startup<br/>or POST /model/reload| D[main.py<br/>FastAPI app]
```

| File | Purpose |
|---|---|
| `src/config.py` | Reads settings from environment variables |
| `src/data.py` | Loads the Wine dataset, stratified 70/30 split |
| `src/train.py` | Trains, evaluates, runs the quality gate, saves a new version |
| `src/predict.py` | Loads the model and returns labels and probabilities |
| `src/main.py` | FastAPI app: schemas, endpoints, reload, stats |
| `tests/` | API tests and quality gate tests |

## Quick start

Requires Python 3.12.

```bash
git clone https://github.com/ayushvarma7/fastapi-wine-classifier-api.git
cd fastapi-wine-classifier-api
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set API_KEY

cd src
python train.py             # train and save version 1
uvicorn main:app --reload --env-file ../.env
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the Swagger UI.

To retrain and swap the model while the server runs:

```bash
python train.py
curl -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: <your API_KEY>"
```

![Quality gate accept and reject](assets/train_quality_gate.jpg)

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/` | Health check and loaded model version |
| POST | `/predict` | Prediction for one sample |
| POST | `/predict/batch` | Predictions for 1 to 100 samples |
| GET | `/example/{class_id}` | A real sample of that class (404 if unknown) |
| GET | `/model/info` | Version, hyperparameters, metrics, feature importances |
| POST | `/model/reload` | Loads the latest accepted model (needs `X-API-Key`) |
| GET | `/stats` | Prediction counts, average confidence, warning counts |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "alcalinity_of_ash": 11.2,
  "magnesium": 100, "total_phenols": 2.65, "flavanoids": 2.76,
  "nonflavanoid_phenols": 0.26, "proanthocyanins": 1.28, "color_intensity": 4.38,
  "hue": 1.05, "od280_od315_of_diluted_wines": 3.4, "proline": 1050}'
```

```json
{
  "response": 0,
  "cultivar": "cultivar_0",
  "confidence": 0.995,
  "probabilities": {"cultivar_0": 0.995, "cultivar_1": 0.0, "cultivar_2": 0.005},
  "warnings": [],
  "model_version": 1
}
```

Invalid input (for example a negative value) returns 422. Prediction endpoints return 503 if no model has been trained yet. Reload returns 403 if `API_KEY` is not set and 401 if the key is wrong.

### Screenshots

| | |
|---|---|
| Swagger UI ![Swagger UI](assets/docs.jpg) | Prediction ![Predict response](assets/api_response.jpg) |
| Out-of-range warning ![Out-of-range warning](assets/predict_warning.jpg) | Validation error ![Validation error](assets/validation_422.jpg) |
| Batch prediction ![Batch prediction](assets/batch_predict.jpg) | Unknown class ![404 for unknown class](assets/example_404.jpg) |
| Model info ![Model info](assets/model_info.jpg) | Stats ![Prediction stats](assets/stats.jpg) |
| Reload, wrong key ![Reload with wrong key](assets/reload_401.jpg) | Reload, right key ![Reload with the right key](assets/reload_success.jpg) |

## Tests and CI

```bash
pytest -v       # from the project root, after training
```

18 tests cover predictions, validation errors, warnings, stats, reload auth, and the quality gate (accept and reject). The GitHub Actions workflow (`.github/workflows/ci.yml`) trains the model, fails the build if the gate rejects it, and runs the tests.

![pytest output](assets/pytest.jpg)

## Configuration

| Variable | Default | Used for |
|---|---|---|
| `ACCURACY_THRESHOLD` | `0.9` | Quality gate |
| `API_KEY` | not set (reload disabled) | `POST /model/reload` |
| `LOW_CONFIDENCE_THRESHOLD` | `0.6` | Low-confidence count in `/stats` |
| `MODEL_DIR` | `model/` | Where models are saved and loaded |

## Troubleshooting

| Problem | Fix |
|---|---|
| `/predict` returns 503 | Run `python train.py`, then reload or restart uvicorn |
| `/model/reload` returns 403 | Start uvicorn with `--env-file ../.env` and set `API_KEY` |
| `ModuleNotFoundError: No module named 'predict'` | Run uvicorn from `src/` |
| `train.py` prints `REJECTED` | The model missed the threshold; the previous model is still served |
