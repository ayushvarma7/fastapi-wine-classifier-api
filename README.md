# FastAPI Lab: Wine Classifier API with a Quality Gate, Hot Reload, and Monitoring

This lab serves a machine learning model as a REST API with **FastAPI** and **uvicorn**. It trains a **Random Forest** on the sklearn **Wine** dataset. A new model is saved as the next **version** only if it passes a **quality gate**. The API returns predictions with class probabilities and can **hot-reload** a newly accepted model without restarting; reloading is protected by an **API key**. It also counts served predictions for **monitoring**. Settings come from environment variables, and a **GitHub Actions** workflow trains the model and runs 18 `pytest` tests on every push.

**Author:** Ayush Varma ([@ayushvarma7](https://github.com/ayushvarma7))
**Repository:** [github.com/ayushvarma7/fastapi-wine-classifier-api](https://github.com/ayushvarma7/fastapi-wine-classifier-api)

Based on [FastAPI Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) from Prof. Ramin Mohammadi's MLOps course.

---

## 1. What this project does

The project has two parts: a **training script** that decides whether a new model is good enough, and an **API** that serves the accepted model.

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

**Training (`src/train.py`):** loads the Wine data, splits it 70/30 (stratified), trains a Random Forest, and scores it with 5-fold cross-validation and on the test set. The quality gate compares `cv_accuracy` with a threshold. If the model passes, it is saved as the next version together with a metadata file. If it fails, the model already being served is left alone and the scores are written to `last_rejected.json`.

**Serving (`src/main.py`):** when uvicorn starts, the app loads the model and metadata **once** and keeps them in memory. Each request is validated by Pydantic before it reaches the model. Responses include the class, the probabilities, warnings for unusual inputs, and the model version. After a retrain, `POST /model/reload` loads the new version while the server keeps running.

| File | What it does |
|---|---|
| `src/config.py` | Reads settings from environment variables (`ACCURACY_THRESHOLD`, `API_KEY`, `LOW_CONFIDENCE_THRESHOLD`, `MODEL_DIR`) |
| `src/data.py` | Loads the Wine dataset, defines feature and class names, stratified 70/30 split |
| `src/train.py` | Trains, evaluates with cross-validation, runs the quality gate, saves a new version or a rejection report |
| `src/predict.py` | Loads the model files; returns predicted labels and class probabilities |
| `src/main.py` | FastAPI app: request/response schemas, endpoints, reload, stats, error handling, latency middleware |
| `tests/test_api.py` | 16 API tests using FastAPI's `TestClient` |
| `tests/test_training.py` | 2 quality gate tests (accept and version, reject keeps the old model) |
| `.github/workflows/ci.yml` | Trains the model (the build fails if the gate rejects it) and runs all tests on every push to `main` |
| `.env.example` | Template for the environment variables |

### Endpoints

In the Swagger UI the endpoints are grouped by tag.

| Tag | Method | Path | What it returns |
|---|---|---|---|
| health | GET | `/` | Health check, whether a model is loaded, and its version |
| prediction | POST | `/predict` | Class id, class name, confidence, probability of each class, out-of-range warnings, model version |
| prediction | POST | `/predict/batch` | Predictions for 1 to 100 samples in one request |
| prediction | GET | `/example/{class_id}` | A real sample of that class from the dataset, ready to paste into `/predict` (404 for an unknown id) |
| model | GET | `/model/info` | Version, model type, hyperparameters, metrics, quality gate result, feature importances |
| model | POST | `/model/reload` | Loads the latest accepted model without a restart; needs the `X-API-Key` header |
| monitoring | GET | `/stats` | Predictions served since startup: per class, average confidence, low-confidence and out-of-range counts |

---

## 2. Base lab vs. my version

| Area | Base lab | My version |
|---|---|---|
| Dataset | Iris (150 samples, 4 features) | **Wine** (178 samples, 13 features), stratified split |
| Model | `DecisionTreeClassifier(max_depth=3)` | **`RandomForestClassifier`** (200 trees, `max_depth=6`), settable from the command line |
| Evaluation | none | 5-fold CV accuracy, test accuracy, macro F1, per-class precision/recall |
| Saving the model | always overwrites `iris_model.pkl` | **quality gate**: saved as the next **version** only if `cv_accuracy >= threshold`; otherwise rejected |
| Model metadata | none | `model_metadata.json`: version, params, metrics, gate result, feature importances, training ranges |
| Model loading | `joblib.load` on **every** request | loaded **once at startup** (`lifespan`) |
| Updating the model | restart the server | `POST /model/reload`, protected by an API key |
| Endpoints | 2 (`/`, `/predict`) | 7 (`/`, `/predict`, `/predict/batch`, `/example/{id}`, `/model/info`, `/model/reload`, `/stats`) |
| `/predict` response | `{"response": 0}` | class id, class name, confidence, probabilities, warnings, model version |
| Input validation | types only | value limits (`ge=0`, `le=100`), batch size 1 to 100 |
| Unusual inputs | silently predicted | warning when a feature is outside the training range |
| Errors | 500 only | 401, 403, 404, 422, 500, 503 |
| Monitoring | none | `/stats` counters and an `X-Process-Time-Ms` header on every response |
| Configuration | hard-coded | environment variables via `.env` |
| Swagger docs | one "default" group | tags, author contact, field descriptions, example body, documented error codes |
| Tests / CI | none | 18 `pytest` tests and a GitHub Actions workflow |

---

## 3. Changes I made

### Change 1: Wine dataset and Random Forest instead of Iris and a Decision Tree

**Original behavior:** a `DecisionTreeClassifier(max_depth=3)` trained on Iris. `train.py` saved the model without evaluating it.

**New behavior:**

1. The dataset is **Wine**: 178 samples, **13 chemical features** (alcohol, flavanoids, proline, color intensity, ...) and 3 cultivars (grape varieties). The split is **stratified**, so each class has the same share in train and test.
2. The model is a **`RandomForestClassifier`** (200 trees, `max_depth=6`, `random_state=12` for repeatable results). The number of trees and the depth can be changed with `--n-estimators` and `--max-depth`.
3. `train.py` now **evaluates** the model: 5-fold cross-validation accuracy on the training set, plus test accuracy, macro F1, and per-class precision and recall.
4. `train.py` writes **`model/model_metadata.json`** with the version, model type, hyperparameters, metrics, quality gate result, feature importances, training time, and the min/max of each feature in the training data.

**Why Random Forest:** on the same Wine split, the original Decision Tree setup is clearly weaker.

| Model | Test accuracy | 5-fold CV accuracy (full dataset) |
|---|---|---|
| DecisionTreeClassifier (max_depth=3), original setup | 0.9444 | 0.8932 |
| **RandomForestClassifier** (200 trees, max_depth=6) | **1.0000** | **0.9665** |

The test accuracy of 1.0 comes from a small test set (54 samples) on an easy dataset. It is not a realistic estimate, so the quality gate uses cross-validation accuracy instead (Change 2).

The most important features in the trained forest are `color_intensity`, `flavanoids`, `proline`, and `od280_od315_of_diluted_wines`.

### Change 2: Quality gate and model versioning in `train.py`

**Original behavior:** `train.py` always overwrote the model file, so a worse model would replace a good one and be served right away.

**New behavior:**

1. After training, a **quality gate** (`quality_gate()` in `train.py`) compares `cv_accuracy` with a threshold. The threshold comes from `--threshold` on the command line, or from the `ACCURACY_THRESHOLD` environment variable (default `0.9`).
2. **Pass (accept path):** the model is saved as the next **version** (1, 2, 3, ...), and `model_metadata.json` records the version and the gate result. The script exits with code **0**.
3. **Fail (reject path):** the served model files are **not touched**. The scores go to `model/last_rejected.json`, and the script exits with code **1**, which also fails the CI build.
4. Every prediction response includes `model_version`, so you can tell which model answered.

This is the same idea as the quality gate in my Airflow Lab 2, applied to the training script: a model only reaches users if it is good enough.

### Change 3: New API features

| Feature | Original | New |
|---|---|---|
| Model loading | `joblib.load` on **every** request | Loaded **once at startup** with a FastAPI `lifespan` handler and kept in `app.state` |
| `/predict` response | `{"response": 0}` | Class id, class name, `confidence`, `probabilities` for all classes, `warnings`, `model_version` |
| Batch prediction | none | `POST /predict/batch`: 1 to 100 samples, one model call for all rows |
| Model info | none | `GET /model/info` serves `model_metadata.json` (without the internal feature ranges) |
| Hot reload | restart the server | `POST /model/reload` loads the latest accepted model (see 3.1) |
| Monitoring | none | `GET /stats`: predictions per class, average confidence, low-confidence count, predictions with range warnings |
| Example inputs | none | `GET /example/{class_id}` returns a real sample; **404** with `HTTPException` for an unknown id |
| Input validation | types only | Pydantic `Field(ge=0)` on every feature, `le=100` on alcohol, batch size limits; invalid input returns **422** |
| Out-of-range inputs | silently predicted | `warnings` lists each feature outside the min/max seen in training (a simple input drift check) |
| Missing model | crash with 500 | Server still starts; prediction endpoints return **503** with a message to run `train.py` |
| Latency | not measured | Middleware adds an `X-Process-Time-Ms` header to every response |
| Swagger docs | one "default" group, no example | Tags, author contact, field descriptions, a filled example request body, documented 401/403/404/503 responses |

#### 3.1 What the API key is for

`POST /model/reload` changes which model answers **every** caller, so it is an admin action. Without protection, anyone who can reach the API could swap the served model. The endpoint therefore requires an `X-API-Key` header that matches the `API_KEY` environment variable:

| Situation | Response |
|---|---|
| `API_KEY` not set on the server | **403**: reload is disabled |
| Header missing or wrong | **401**: `Invalid or missing X-API-Key` |
| Header matches | **200**: `{"reloaded": true, "previous_version": N, "current_version": M}` |

The key is compared with `secrets.compare_digest`, which takes the same time whether the guess is close or not. The prediction endpoints do **not** need a key. The key lives in `.env`, which git ignores; only `.env.example` is committed.

#### 3.2 How the monitoring counters work

`/stats` keeps in-memory counters for every prediction served since the server started. Each one is an early sign that incoming data has changed:

* **`predictions_per_class`**: a sudden change in the class mix.
* **`average_confidence`** and **`low_confidence_predictions`** (below `LOW_CONFIDENCE_THRESHOLD`, default 0.6): the model is less sure than usual.
* **`predictions_with_range_warnings`**: inputs outside the range seen in training.

The counters reset when the server restarts.

**FastAPI concepts used:** `lifespan` events, `app.state`, Pydantic `BaseModel` with `Field` constraints and `json_schema_extra`, nested request models (`List[WineData]`), `response_model`, path parameters, `Header` parameters, `HTTPException` (401, 403, 404, 500, 503), automatic 422 validation errors, documented `responses`, HTTP middleware, `openapi_tags`, and `TestClient`.

### Change 4: Configuration through environment variables

| Variable | Default | Used by |
|---|---|---|
| `ACCURACY_THRESHOLD` | `0.9` | Quality gate in `train.py` |
| `API_KEY` | not set (reload disabled) | `POST /model/reload` |
| `LOW_CONFIDENCE_THRESHOLD` | `0.6` | Low-confidence count in `GET /stats` |
| `MODEL_DIR` | `<project>/model` | `train.py` and the API |

`.env.example` is the template. `uvicorn --env-file ../.env` loads it for the API. `.env` is ignored by git because it holds the API key.

### Change 5: Tests and CI

* **18 tests.** `tests/test_api.py` (16 tests) covers:
  * health, single and batch prediction, and a round trip for each class (`/example/{id}` then `/predict`);
  * 422 for a missing field, a negative value, and an empty batch;
  * the out-of-range warning, `/model/info`, and the 404;
  * `/stats` counting;
  * reload with no key (403), a wrong key (401), and the right key (200).

  `tests/test_training.py` (2 tests) runs the quality gate in a temporary folder. Accepting twice gives versions 1 and 2. A weak model (1 tree, depth 1) is rejected, and the saved model stays byte-for-byte the same.
* **GitHub Actions** (`.github/workflows/ci.yml`): on every push to `main` and on pull requests, it installs the requirements, runs `train.py --threshold 0.9` (the build fails if the gate rejects the model), runs `pytest`, and uploads the JUnit XML report.

### Supporting fixes to the original lab

| Problem in the original lab | Fix |
|---|---|
| The README says `uvicorn app:main --reload`, which fails; the file is `main.py` and the instance is `app` | Use `uvicorn main:app --reload` |
| Model path `"../model/iris_model.pkl"` is relative to the **current directory**, so the app only works when started from `src/` | Paths are built from `__file__` (or `MODEL_DIR`), so they work from any directory |
| `fastapi[all]==0.111.1` and `scikit-learn==1.5.1` are old and have no wheels for recent Python | Updated and pinned in `requirements.txt` |

---

## 4. Requirements

| Requirement | Version | Notes |
|---|---|---|
| OS | macOS, Linux, or Windows | Commands below are for macOS/Linux; Windows differences are noted |
| Python | **3.12** | Tested locally and in CI |
| fastapi[standard] | 0.162.0 | Includes uvicorn, and python-dotenv for `--env-file` |
| scikit-learn | 1.9.1 | |
| pytest / httpx | 9.2.0 / 0.28.1 | For the tests (`TestClient` uses httpx) |
| Git | any recent | |
| Browser | any | For the Swagger UI at `/docs` |

All Python packages are pinned in `requirements.txt`.

---

## 5. Setup from scratch

All commands run from the project folder unless stated otherwise.

### 5.1 Install Python 3.12 (macOS)

If you don't have Homebrew, install it from [brew.sh](https://brew.sh). Then:

```bash
brew install python@3.12
/opt/homebrew/bin/python3.12 --version
```

On Linux, install Python 3.12 with your package manager. On Windows, use the installer from [python.org](https://www.python.org/downloads/).

### 5.2 Clone the repo and create a virtual environment

```bash
git clone https://github.com/ayushvarma7/fastapi-wine-classifier-api.git
cd fastapi-wine-classifier-api
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

The virtual environment keeps every package inside `.venv/`, so nothing is installed globally.

### 5.3 Create `.env`

```bash
cp .env.example .env
```

Open `.env` and set `API_KEY` to a value of your choice. The other values can stay at their defaults. Rules for this file: no spaces around `=`, and one variable per line.

### 5.4 Project structure

```
fastapi-wine-classifier-api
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

## 6. Running the lab

### 6.1 Train the model

```bash
source .venv/bin/activate
cd src
python train.py
```

### 6.2 Try the reject path

Either raise the threshold or train a deliberately weak model:

```bash
python train.py --threshold 0.99
python train.py --n-estimators 1 --max-depth 1
```

Both print `REJECTED` and exit with code 1. The served `wine_model.pkl` and its version number do not change.

### 6.3 Start the API

Still in `src/`:

```bash
uvicorn main:app --reload --env-file ../.env
```

* `main` is the file `main.py` and `app` is the FastAPI instance inside it.
* `--reload` restarts the server when you save a code change (for development only).
* `--env-file ../.env` loads your settings. Without it the API still works, but `/model/reload` returns 403 because `API_KEY` is not set.

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the Swagger UI. To call an endpoint: open it, click **Try it out**, fill in the parameters or request body (`/predict` has an example filled in), and click **Execute**.

### 6.4 Retrain and hot-reload

With the server running, open a second terminal:

```bash
source .venv/bin/activate
cd src
python train.py                                         # ACCEPTED: saved model version N+1
curl -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: <your API_KEY>"
```

Or use **POST /model/reload** in the Swagger UI and type the key in the `x-api-key` field. New predictions now show the new `model_version`, with no restart.

### 6.5 Run the tests

From the project root (train the model first):

```bash
pytest -v
```

---

## 7. What a successful run looks like

### 7.1 Training: accept and reject paths

The first run passes the gate (`cv_accuracy` 0.9753 ≥ 0.9) and is saved as a new version. The run with 1 tree of depth 1 scores 0.5727, is **rejected**, and the script exits with code 1. The previous model stays in place.

![Quality gate accept and reject](assets/train_quality_gate.jpg)

`model/last_rejected.json` after the rejected run:

```json
{
  "params": {"n_estimators": 1, "max_depth": 1},
  "metrics": {"cv_accuracy": 0.5727, "accuracy": 0.5926, "f1_macro": 0.5051},
  "quality_gate": {"metric": "cv_accuracy", "threshold": 0.9, "passed": false}
}
```

### 7.2 Swagger UI

All seven endpoints, grouped by tag, with the author contact link.

![Swagger UI](assets/docs.jpg)

### 7.3 Single prediction

`POST /predict` with the built-in example: class `cultivar_0` with 0.995 confidence, the probability of each class, no warnings, and the model version. The response headers include `x-process-time-ms`.

![Predict response](assets/api_response.jpg)

### 7.4 Out-of-range warning

The same sample with `"proline": 5000`. The prediction is still returned, and `warnings` shows that proline is far outside the training range [278, 1680].

![Out-of-range warning](assets/predict_warning.jpg)

### 7.5 Input validation (422)

The same sample with `"hue": -1.05`. Pydantic rejects it before it reaches the model and says which field failed and why.

![Validation error](assets/validation_422.jpg)

### 7.6 Batch prediction

`POST /predict/batch` with a class 0 and a class 2 sample from `/example`. The model runs once for both rows. The class 0 sample (the first row of the dataset) has an `od280` value just above the training maximum, so it gets a warning.

![Batch prediction](assets/batch_predict.jpg)

### 7.7 Unknown class (404)

`GET /example/9`: `HTTPException` returns 404 with a clear message.

![404 for unknown class](assets/example_404.jpg)

### 7.8 Model info

`GET /model/info`: version, model type, hyperparameters, metrics, and the quality gate result (feature importances further down).

![Model info](assets/model_info.jpg)

### 7.9 Hot reload: wrong key, then right key

With a wrong key, reload returns **401** and the model does not change:

![Reload with wrong key](assets/reload_401.jpg)

After `python train.py` accepted a new version, reload with the right key switches the server from version 2 to version 3 without a restart:

![Reload with the right key](assets/reload_success.jpg)

### 7.10 Prediction statistics

`GET /stats` after 8 predictions: the class mix, average confidence 0.856, no low-confidence answers, and 3 predictions with range warnings.

![Prediction stats](assets/stats.jpg)

### 7.11 Tests

All 18 tests pass.

![pytest output](assets/pytest.jpg)

---

## 8. Example requests with curl

The same calls without the Swagger UI. Replace `change-me` with your `API_KEY`.

```bash
# Health
curl http://127.0.0.1:8000/

# Single prediction
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "alcalinity_of_ash": 11.2,
  "magnesium": 100, "total_phenols": 2.65, "flavanoids": 2.76,
  "nonflavanoid_phenols": 0.26, "proanthocyanins": 1.28, "color_intensity": 4.38,
  "hue": 1.05, "od280_od315_of_diluted_wines": 3.4, "proline": 1050}'

# Batch prediction using two example samples
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" \
  -d "{\"samples\": [$(curl -s http://127.0.0.1:8000/example/0), $(curl -s http://127.0.0.1:8000/example/2)]}"

# Example sample, and the 404
curl http://127.0.0.1:8000/example/2
curl http://127.0.0.1:8000/example/9

# Model info and stats
curl http://127.0.0.1:8000/model/info
curl http://127.0.0.1:8000/stats

# Reload (401 without the key, 200 with it)
curl -X POST http://127.0.0.1:8000/model/reload
curl -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: change-me"
```

Single prediction response:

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

---

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `pip install` fails or packages don't import | Wrong Python version. Recreate `.venv` with Python 3.12 |
| `/predict` returns 503 "Model not loaded" | No accepted model yet. Run `python train.py` in `src/`, then call `/model/reload` or restart uvicorn |
| `train.py` prints `REJECTED` and exits with 1 | The model did not pass the gate. Lower `--threshold` or use a stronger model; the old model is still served |
| `/model/reload` returns 403 | `API_KEY` is not set. Start uvicorn with `--env-file ../.env` |
| `/model/reload` returns 401 | The `X-API-Key` header does not match `API_KEY` in `.env` |
| Changed `.env` but nothing happened | `.env` is only read at startup. Stop uvicorn (**Ctrl+C**) and start it again |
| `ModuleNotFoundError: No module named 'predict'` | uvicorn was started outside `src/`. Run `cd src` first, or use `uvicorn main:app --app-dir src --env-file .env` from the project root |
| `Error loading ASGI app. Could not import module "app"` | You used `uvicorn app:main` (from the original README). The correct command is `uvicorn main:app` |
| `Address already in use` | Another server is on port 8000. Stop it (`lsof -i :8000`), or use `--port 8001` |
| Tests fail with 503 | Train the model before running `pytest` |

---

## 10. Cleanup

Nothing is installed outside the project folder.

```bash
deactivate
rm -rf .venv .env model/*.pkl model/*.json
```
