# FastAPI Lab: Serving a Wine Cultivar Classifier as a REST API

This lab serves a machine learning model as a REST API with **FastAPI** and **uvicorn**. It trains a **Random Forest** on the sklearn **Wine** dataset, saves the model with a metadata file, and serves it through five endpoints: health check, single prediction with class probabilities, batch prediction, model info, and example samples. Input is validated with Pydantic, errors use the right HTTP status codes, and the API is covered by `pytest` tests.

**Author:** Ayush Varma ([@ayushvarma7](https://github.com/ayushvarma7))
**Repository:** [github.com/ayushvarma7/lab_03](https://github.com/ayushvarma7/lab_03)

Based on [FastAPI Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs) from Prof. Ramin Mohammadi's MLOps course.

---

## 1. What this project does

```mermaid
flowchart LR
    A[data.py<br/>load + split Wine] --> B[train.py<br/>Random Forest]
    B --> C[(model/wine_model.pkl<br/>model/model_metadata.json)]
    C -->|loaded once at startup| D[main.py<br/>FastAPI app]
    D --> E[uvicorn :8000]
    E --> F[Client: Swagger UI / curl / tests]
```

| File | What it does |
|---|---|
| `src/data.py` | Loads the Wine dataset, defines feature and class names, stratified 70/30 split |
| `src/train.py` | Trains the Random Forest, evaluates it, saves the model and `model_metadata.json` |
| `src/predict.py` | Loads the model files, returns predicted labels and class probabilities |
| `src/main.py` | FastAPI app: request/response schemas, endpoints, error handling |
| `tests/test_api.py` | 12 `pytest` tests that call the API through FastAPI's `TestClient` |

### Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/` | Health check and whether the model is loaded |
| POST | `/predict` | Class id, class name, confidence, probability of every class, out-of-range warnings |
| POST | `/predict/batch` | Predictions for 1 to 100 samples in one request |
| GET | `/model/info` | Model type, hyperparameters, test metrics, feature importances, training time |
| GET | `/example/{class_id}` | A real sample of that class from the dataset, ready to paste into `/predict` (404 for an unknown id) |

---

## 2. Changes I made

### Change 1: Wine dataset and Random Forest instead of Iris and Decision Tree

**Original behavior:** a `DecisionTreeClassifier(max_depth=3)` trained on Iris (4 features). Nothing was evaluated; `train.py` only saved the model.

**New behavior:**

1. The dataset is **Wine**: 178 samples, **13 chemical features** (alcohol, flavanoids, proline, ...), 3 cultivars. The split is now **stratified**, so each class keeps the same proportion in train and test.
2. The model is a **`RandomForestClassifier`** (200 trees, `max_depth=6`, `random_state=12`).
3. `train.py` now **evaluates** the model and prints accuracy, macro F1, and per-class precision/recall.
4. `train.py` also writes **`model/model_metadata.json`**: model type, hyperparameters, metrics, feature importances, training time, and the min/max of every feature in the training data.

Why Random Forest: on the same Wine split, the original Decision Tree setup is clearly weaker.

| Model | Test accuracy | 5-fold CV accuracy |
|---|---|---|
| DecisionTreeClassifier (max_depth=3), original setup | 0.9444 | 0.8932 |
| **RandomForestClassifier** (200 trees, max_depth=6) | **1.0000** | **0.9665** |

The 1.0 on the test set comes from a small test set (54 samples) on an easy dataset; the cross-validation score (0.9665) is the more realistic number.

### Change 2: New API features

| Feature | Original | New |
|---|---|---|
| Model loading | `joblib.load` on **every** request | Loaded **once at startup** with a FastAPI `lifespan` handler and kept in `app.state` |
| `/predict` response | `{"response": 0}` | Class id, class name, `confidence`, `probabilities` for all classes, `warnings` |
| Batch prediction | none | `POST /predict/batch`: 1 to 100 samples, one model call for all rows |
| Model info | none | `GET /model/info` serves `model_metadata.json` (without the internal feature ranges) |
| Example inputs | none | `GET /example/{class_id}` returns a real sample; **404** with `HTTPException` for an unknown id |
| Input validation | type checks only | Pydantic `Field(ge=0)` on every feature, `le=100` on alcohol, batch size limits; invalid input returns **422** |
| Out-of-range inputs | silently predicted | Response `warnings` lists every feature outside the min/max seen in training (a simple input drift check) |
| Missing model | crash with 500 | Server still starts; prediction endpoints return **503** with a message to run `train.py` |
| Latency | not measured | Middleware adds an `X-Process-Time-Ms` header to every response |
| Swagger docs | no example body | API title, description, field descriptions, and a filled example request body |

**FastAPI concepts used:** `lifespan` events, `app.state`, Pydantic `BaseModel` with `Field` constraints and `json_schema_extra`, nested request models (`List[WineData]`), `response_model`, path parameters, `HTTPException` (404, 500, 503), automatic 422 validation errors, HTTP middleware, `TestClient`.

### Change 3: Tests

`tests/test_api.py` has 12 tests: health check, single and batch prediction, a round trip for every class (`/example/{id}` then `/predict`), 422 for a missing field, a negative value and an empty batch, the out-of-range warning, `/model/info`, and the 404 on `/example/7`.

### Supporting fixes to the original lab

| Problem in the original lab | Fix |
|---|---|
| The README says `uvicorn app:main --reload`, which fails; the file is `main.py` and the instance is `app` | Use `uvicorn main:app --reload` |
| Model path `"../model/iris_model.pkl"` is relative to the **current directory**, so the app only works when started from `src/` | Paths are built from `__file__`, so they work from any directory |
| `fastapi[all]==0.111.1` and `scikit-learn==1.5.1` are old and have no wheels for recent Python | Updated and pinned in `requirements.txt` |

---

## 3. Requirements

| Requirement | Version |
|---|---|
| OS | macOS, Linux, or Windows |
| Python | 3.12 (tested) |
| fastapi[standard] | 0.162.0 (includes uvicorn) |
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
```

### Project structure

```
lab_03
├── assets/                 # screenshots used in this README
├── model/                  # created by train.py (ignored by git)
│   ├── wine_model.pkl
│   └── model_metadata.json
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_api.py
├── conftest.py             # puts src/ on the path for pytest
├── README.md
└── requirements.txt
```

---

## 5. Running the lab

### 5.1 Train the model

```bash
cd src
python train.py
```

Expected output:

```
Model saved to .../lab_03/model/wine_model.pkl
Test accuracy: 1.0  |  Macro F1: 1.0
  cultivar_0: precision=1.000 recall=1.000
  cultivar_1: precision=1.000 recall=1.000
  cultivar_2: precision=1.000 recall=1.000
```

### 5.2 Start the API

Still in `src/`:

```bash
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the Swagger UI.

![API docs](assets/docs.jpg)

To test an endpoint: open it, click **Try it out**, edit the request body (an example is already filled in), and click **Execute**.

![API response](assets/api_response.jpg)

### 5.3 Run the tests

From the project root (the model must be trained first):

```bash
pytest -v
```

Expected: `12 passed`.

---

## 6. Example requests and responses

**Health check**

```bash
curl http://127.0.0.1:8000/
```
```json
{"status": "healthy", "model_loaded": true}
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
  "warnings": []
}
```

**Out-of-range input** (same body with `"proline": 5000`): the prediction is still returned, with a warning.

```json
{
  "response": 0,
  "cultivar": "cultivar_0",
  "confidence": 0.995,
  "probabilities": {"cultivar_0": 0.995, "cultivar_1": 0.0, "cultivar_2": 0.005},
  "warnings": ["proline=5000.0 is outside the training range [278.0, 1680.0]"]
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
  "model_type": "RandomForestClassifier",
  "params": {"n_estimators": 200, "max_depth": 6, "random_state": 12},
  "dataset": "sklearn Wine (178 samples, 13 features, 3 cultivars)",
  "metrics": {"accuracy": 1.0, "f1_macro": 1.0},
  "feature_importances": {"color_intensity": 0.1725, "flavanoids": 0.1638, "proline": 0.1475, "...": "..."},
  "...": "..."
}
```

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/predict` returns 503 "Model not loaded" | `train.py` was not run, or the server started before it. Run `python train.py` in `src/`, then restart uvicorn |
| `ModuleNotFoundError: No module named 'predict'` | uvicorn was started outside `src/`. Run `cd src` first, or use `uvicorn main:app --app-dir src` from the project root |
| `Error loading ASGI app. Could not import module "app"` | You used `uvicorn app:main`. The correct command is `uvicorn main:app` |
| `Address already in use` | Another server is on port 8000. Stop it, or use `--port 8001` |
| Tests fail with 503 | Train the model before running `pytest` |

---

## 8. Cleanup

```bash
deactivate
rm -rf .venv model/*.pkl model/model_metadata.json
```
