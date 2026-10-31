# FastAPI Lab: Serving a Wine Cultivar Classifier with a Quality Gate, Hot Reload, and Monitoring

This lab serves a machine learning model as a REST API with **FastAPI** and **uvicorn**. It trains a **Random Forest** on the sklearn **Wine** dataset, and the model has to pass a **quality gate** before it is saved as a new **version**. The API serves predictions with class probabilities, can **hot-reload** a newly accepted model without a restart (protected by an API key), and tracks **prediction statistics** for monitoring. Settings come from environment variables, and a **GitHub Actions** workflow trains the model and runs 18 `pytest` tests on every push.

**Author:** Ayush Varma ([@ayushvarma7](https://github.com/ayushvarma7))
**Repository:** [github.com/ayushvarma7/lab_03](https://github.com/ayushvarma7/lab_03)

Based on [FastAPI Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) from Prof. Ramin Mohammadi's MLOps course.

---

## 1. What this project does

```mermaid
flowchart LR
    A[data.py<br/>load + split Wine] --> B[train.py<br/>Random Forest + 5-fold CV]
    B --> G{quality gate<br/>cv_accuracy >= threshold}
    G -->|pass| C[(model/wine_model.pkl<br/>model_metadata.json<br/>version N+1)]
    G -->|fail| R[(model/last_rejected.json<br/>served model unchanged)]
    C -->|loaded at startup<br/>or POST /model/reload| D[main.py<br/>FastAPI app]
    D --> E[uvicorn :8000]
    E --> F[Client: Swagger UI / curl / tests]
```

| File | What it does |
|---|---|
| `src/config.py` | Reads settings from environment variables (`ACCURACY_THRESHOLD`, `API_KEY`, `LOW_CONFIDENCE_THRESHOLD`, `MODEL_DIR`) |
| `src/data.py` | Loads the Wine dataset, defines feature and class names, stratified 70/30 split |
| `src/train.py` | Trains, evaluates with cross-validation, runs the quality gate, saves a new model version or a rejection report |
| `src/predict.py` | Loads the model files, returns predicted labels and class probabilities |
| `src/main.py` | FastAPI app: request/response schemas, endpoints, reload, stats, error handling |
| `tests/test_api.py` | 16 API tests using FastAPI's `TestClient` |
| `tests/test_training.py` | 2 tests for the quality gate (accept + versioning, reject keeps the old model) |
| `.github/workflows/ci.yml` | Trains the model (fails if the gate rejects it) and runs all tests on every push to `main` |
| `.env.example` | Template for the environment variables |

### Endpoints

Endpoints are grouped by tag in the Swagger UI.

| Tag | Method | Path | What it returns |
|---|---|---|---|
| health | GET | `/` | Health check, whether the model is loaded, and its version |
| prediction | POST | `/predict` | Class id, class name, confidence, probability of every class, out-of-range warnings, model version |
| prediction | POST | `/predict/batch` | Predictions for 1 to 100 samples in one request |
| prediction | GET | `/example/{class_id}` | A real sample of that class from the dataset, ready to paste into `/predict` (404 for an unknown id) |
| model | GET | `/model/info` | Version, model type, hyperparameters, metrics, quality gate result, feature importances |
| model | POST | `/model/reload` | Reloads the model from disk without a restart; needs the `X-API-Key` header |
| monitoring | GET | `/stats` | Predictions served since startup: per class, average confidence, low-confidence and out-of-range counts |

---

## 2. Changes I made

### Change 1: Wine dataset and Random Forest instead of Iris and Decision Tree

**Original behavior:** a `DecisionTreeClassifier(max_depth=3)` trained on Iris (4 features). Nothing was evaluated; `train.py` only saved the model.

**New behavior:**

1. The dataset is **Wine**: 178 samples, **13 chemical features** (alcohol, flavanoids, proline, ...), 3 cultivars. The split is now **stratified**, so each class keeps the same proportion in train and test.
2. The model is a **`RandomForestClassifier`** (200 trees, `max_depth=6`, `random_state=12`). Trees and depth can be set from the command line (`--n-estimators`, `--max-depth`).
3. `train.py` now **evaluates** the model: 5-fold cross-validation accuracy on the training set, plus test accuracy, macro F1, and per-class precision/recall.
4. `train.py` writes **`model/model_metadata.json`**: version, model type, hyperparameters, metrics, quality gate result, feature importances, training time, and the min/max of every feature in the training data.

Why Random Forest: on the same Wine split, the original Decision Tree setup is clearly weaker.

| Model | Test accuracy | 5-fold CV accuracy (full dataset) |
|---|---|---|
| DecisionTreeClassifier (max_depth=3), original setup | 0.9444 | 0.8932 |
| **RandomForestClassifier** (200 trees, max_depth=6) | **1.0000** | **0.9665** |

The 1.0 on the test set comes from a small test set (54 samples) on an easy dataset. That is why the quality gate checks cross-validation accuracy instead (Change 2).

### Change 2: Quality gate and model versioning in `train.py`

**Original behavior:** `train.py` always overwrote the model file, so a worse model would replace a good one and be served right away.

**New behavior:**

1. After training, a **quality gate** compares `cv_accuracy` (5-fold CV on the training set) with a threshold. The threshold is `--threshold` on the command line, or the `ACCURACY_THRESHOLD` environment variable (default `0.9`).
2. **Pass:** the model is saved as the next **version** (1, 2, 3, ...), and `model_metadata.json` records the version and the gate result. The script exits with code 0.
3. **Fail:** the served model files are **not touched**. The metrics go to `model/last_rejected.json`, and the script exits with code **1**, so the CI build fails.
4. Every prediction response includes `model_version`, so you can tell which model answered.

This is the same idea as the quality gate in my Airflow Lab 2, applied to the training script.

### Change 3: New API features

| Feature | Original | New |
|---|---|---|
| Model loading | `joblib.load` on **every** request | Loaded **once at startup** with a FastAPI `lifespan` handler and kept in `app.state` |
| `/predict` response | `{"response": 0}` | Class id, class name, `confidence`, `probabilities` for all classes, `warnings`, `model_version` |
| Batch prediction | none | `POST /predict/batch`: 1 to 100 samples, one model call for all rows |
| Model info | none | `GET /model/info` serves `model_metadata.json` (without the internal feature ranges) |
| Hot reload | restart the server | `POST /model/reload` loads the latest accepted model; `X-API-Key` must match `API_KEY` (403 if not configured, 401 if wrong, compared with `secrets.compare_digest`) |
| Monitoring | none | `GET /stats`: predictions per class, average confidence, low-confidence count (below `LOW_CONFIDENCE_THRESHOLD`), predictions with range warnings |
| Example inputs | none | `GET /example/{class_id}` returns a real sample; **404** with `HTTPException` for an unknown id |
| Input validation | type checks only | Pydantic `Field(ge=0)` on every feature, `le=100` on alcohol, batch size limits; invalid input returns **422** |
| Out-of-range inputs | silently predicted | Response `warnings` lists every feature outside the min/max seen in training (a simple input drift check) |
| Missing model | crash with 500 | Server still starts; prediction endpoints return **503** with a message to run `train.py` |
| Latency | not measured | Middleware adds an `X-Process-Time-Ms` header to every response |
| Swagger docs | one "default" group, no example | Endpoints grouped by tag, author contact, field descriptions, filled example request body |

**FastAPI concepts used:** `lifespan` events, `app.state`, Pydantic `BaseModel` with `Field` constraints and `json_schema_extra`, nested request models (`List[WineData]`), `response_model`, path parameters, `Header` parameters, `HTTPException` (401, 403, 404, 500, 503), automatic 422 validation errors, HTTP middleware, `openapi_tags`, `TestClient`.

### Change 4: Configuration through environment variables

| Variable | Default | Used by |
|---|---|---|
| `ACCURACY_THRESHOLD` | `0.9` | Quality gate in `train.py` |
| `API_KEY` | not set (reload disabled) | `POST /model/reload` |
| `LOW_CONFIDENCE_THRESHOLD` | `0.6` | Low-confidence count in `GET /stats` |
| `MODEL_DIR` | `<project>/model` | `train.py` and the API |

`.env.example` is the template; `.env` is ignored by git because it holds the API key.

### Change 5: Tests and CI

* **18 tests.** `tests/test_api.py` (16) covers health, single and batch prediction, a round trip for every class, 422 for a missing field, a negative value and an empty batch, the out-of-range warning, `/model/info`, the 404, `/stats` counting, and reload with no key (403), a wrong key (401) and the right key (200). `tests/test_training.py` (2) runs the quality gate in a temporary folder: accepting twice gives versions 1 and 2, and a weak model (1 tree, depth 1) is rejected while the saved model stays byte-for-byte the same.
* **GitHub Actions** (`.github/workflows/ci.yml`): on every push to `main` and on pull requests, it installs the requirements, runs `train.py --threshold 0.9` (the build fails if the gate rejects the model), runs `pytest`, and uploads the JUnit XML report.

### Supporting fixes to the original lab

| Problem in the original lab | Fix |
|---|---|
| The README says `uvicorn app:main --reload`, which fails; the file is `main.py` and the instance is `app` | Use `uvicorn main:app --reload` |
| Model path `"../model/iris_model.pkl"` is relative to the **current directory**, so the app only works when started from `src/` | Paths are built from `__file__` (or `MODEL_DIR`), so they work from any directory |
| `fastapi[all]==0.111.1` and `scikit-learn==1.5.1` are old and have no wheels for recent Python | Updated and pinned in `requirements.txt` |

---

## 3. Requirements

| Requirement | Version |
|---|---|
| OS | macOS, Linux, or Windows |
| Python | 3.12 (tested locally and in CI) |
| fastapi[standard] | 0.162.0 (includes uvicorn and python-dotenv for `--env-file`) |
| scikit-learn | 1.9.1 |
| pytest / httpx | 9.2.0 / 0.28.1 (for the tests) |

All packages are pinned in `requirements.txt`.

---

## 4. Setup

```bash
git clone https://github.com/ayushvarma7/lab_03.git
cd lab_03
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then change API_KEY in .env
```

### Project structure

```
lab_03
├── .github/workflows/ci.yml   # train + test on every push
├── assets/                    # screenshots used in this README
├── model/                     # created by train.py (ignored by git)
│   ├── wine_model.pkl
│   ├── model_metadata.json
│   └── last_rejected.json     # only after a rejected run
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   └── test_training.py
├── .env.example
├── conftest.py                # puts src/ on the path for pytest
├── README.md
└── requirements.txt
```

---

## 5. Running the lab

### 5.1 Train the model (accept path)

```bash
cd src
python train.py
```

Expected output:

```
Quality gate: cv_accuracy=0.9753 vs threshold=0.9
CV accuracy: 0.9753  |  Test accuracy: 1.0  |  Macro F1: 1.0
  cultivar_0: precision=1.000 recall=1.000
  cultivar_1: precision=1.000 recall=1.000
  cultivar_2: precision=1.000 recall=1.000
ACCEPTED: saved model version 1 to .../lab_03/model/wine_model.pkl
```

### 5.2 Try the reject path

Either raise the threshold or train a weak model:

```bash
python train.py --threshold 0.99
python train.py --n-estimators 1 --max-depth 1
```

Both print `REJECTED: kept the current model; details in .../model/last_rejected.json` and exit with code 1. For the weak model, `last_rejected.json` contains:

```json
{
  "params": {"n_estimators": 1, "max_depth": 1},
  "metrics": {"cv_accuracy": 0.5727, "accuracy": 0.5926, "f1_macro": 0.5051},
  "quality_gate": {"metric": "cv_accuracy", "threshold": 0.9, "passed": false}
}
```

The served `wine_model.pkl` and its version number do not change.

### 5.3 Start the API

Still in `src/`:

```bash
uvicorn main:app --reload --env-file ../.env
```

Without `--env-file` the API still works, but `/model/reload` is disabled (403) because `API_KEY` is not set.

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the Swagger UI.

![API docs](assets/docs.jpg)

To test an endpoint: open it, click **Try it out**, edit the request body (an example is already filled in), and click **Execute**. The response headers include `x-process-time-ms`.

![API response](assets/api_response.jpg)

### 5.4 Retrain and hot-reload

With the server running, open a second terminal:

```bash
cd src
python train.py                                         # ACCEPTED: saved model version 2
curl -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: change-me"
```
```json
{"reloaded": true, "previous_version": 1, "current_version": 2}
```

New predictions now show `"model_version": 2`, with no restart.

### 5.5 Run the tests

From the project root (the model must be trained first):

```bash
pytest -v
```

Expected: `18 passed`.

---

## 6. Example requests and responses

**Health check**

```bash
curl http://127.0.0.1:8000/
```
```json
{"status": "healthy", "model_loaded": true, "model_version": 1}
```

**Single prediction**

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

**Out-of-range input** (same body with `"proline": 5000`): the prediction is still returned, with a warning.

```json
{
  "response": 0,
  "cultivar": "cultivar_0",
  "confidence": 0.995,
  "probabilities": {"cultivar_0": 0.995, "cultivar_1": 0.0, "cultivar_2": 0.005},
  "warnings": ["proline=5000.0 is outside the training range [278.0, 1680.0]"],
  "model_version": 1
}
```

**Invalid input** (same body with `"hue": -1.05`): **422**.

```json
{"detail": [{"type": "greater_than_equal", "loc": ["body", "hue"], "msg": "Input should be greater than or equal to 0", "input": -1.05, "ctx": {"ge": 0.0}}]}
```

**Example sample and unknown class**

```bash
curl http://127.0.0.1:8000/example/2     # returns a cultivar_2 sample
curl http://127.0.0.1:8000/example/9     # 404
```
```json
{"detail": "Class 9 not found. Valid ids: 0 to 2"}
```

**Batch prediction**

```bash
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" \
  -d "{\"samples\": [$(curl -s http://127.0.0.1:8000/example/0), $(curl -s http://127.0.0.1:8000/example/2)]}"
```
```json
{"count": 2, "predictions": [{"response": 0, "cultivar": "cultivar_0", ...}, {"response": 2, "cultivar": "cultivar_2", ...}]}
```

**Model info**

```bash
curl http://127.0.0.1:8000/model/info
```
```json
{
  "version": 1,
  "model_type": "RandomForestClassifier",
  "params": {"n_estimators": 200, "max_depth": 6, "random_state": 12},
  "dataset": "sklearn Wine (178 samples, 13 features, 3 cultivars)",
  "metrics": {"cv_accuracy": 0.9753, "accuracy": 1.0, "f1_macro": 1.0},
  "quality_gate": {"metric": "cv_accuracy", "threshold": 0.9, "passed": true},
  "feature_importances": {"color_intensity": 0.1725, "flavanoids": 0.1638, "proline": 0.1475, "...": "..."},
  "...": "..."
}
```

**Reload errors**

```bash
curl -X POST http://127.0.0.1:8000/model/reload                       # 401
```
```json
{"detail": "Invalid or missing X-API-Key"}
```
If the server was started without `API_KEY`: **403** `{"detail": "Reload is disabled. Set API_KEY to enable it."}`

**Prediction statistics**

```bash
curl http://127.0.0.1:8000/stats
```
```json
{
  "uptime_seconds": 35.7,
  "total_predictions": 2,
  "predictions_per_class": {"cultivar_0": 1, "cultivar_1": 1, "cultivar_2": 0},
  "average_confidence": 0.9466,
  "low_confidence_threshold": 0.6,
  "low_confidence_predictions": 0,
  "predictions_with_range_warnings": 0
}
```

The counters are in memory and reset when the server restarts.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/predict` returns 503 "Model not loaded" | No accepted model yet. Run `python train.py` in `src/`, then call `/model/reload` or restart uvicorn |
| `train.py` prints `REJECTED` and exits with 1 | The model did not pass the gate. Lower `--threshold` or use a stronger model; the old model is still served |
| `/model/reload` returns 403 | `API_KEY` is not set. Start uvicorn with `--env-file ../.env` |
| `/model/reload` returns 401 | The `X-API-Key` header does not match `API_KEY` in `.env` |
| `ModuleNotFoundError: No module named 'predict'` | uvicorn was started outside `src/`. Run `cd src` first, or use `uvicorn main:app --app-dir src --env-file .env` from the project root |
| `Error loading ASGI app. Could not import module "app"` | You used `uvicorn app:main`. The correct command is `uvicorn main:app` |
| `Address already in use` | Another server is on port 8000. Stop it, or use `--port 8001` |
| Tests fail with 503 | Train the model before running `pytest` |

---

## 8. Cleanup

```bash
deactivate
rm -rf .venv .env model/*.pkl model/*.json
```
