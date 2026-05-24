# Design Document

## Liver Disease Prediction System

---

## Overview

The Liver Disease Prediction System is a Flask-based web application that integrates a scikit-learn machine learning pipeline with a MySQL database to provide healthcare professionals with rapid, data-driven liver disease risk assessments. The system accepts structured patient medical parameters via a web form, preprocesses the data through a trained pipeline, runs inference against one of four supported classifiers, and returns a binary prediction with a probability score. Results are persisted to the database and made available as downloadable PDF reports.

**Key design goals:**
- Correctness: the preprocessing pipeline applied at inference must be identical to the one used during training (no training-serving skew)
- Security: all patient data is protected behind authentication and role-based access control; all database interactions use parameterized queries
- Reliability: graceful error handling at every layer so clinical workflows are not disrupted by transient failures
- Maintainability: clear separation between the UI, data processing, ML, and database layers

**Research findings informing this design:**
- scikit-learn `Pipeline` objects bundle preprocessing and model steps into a single serializable artifact, eliminating training-serving skew when persisted with `joblib` ([scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html))
- Flask-Login provides session management, `@login_required` decorators, and a `current_user` proxy that integrates cleanly with role-based access control ([Flask-Login docs](https://flask-login.readthedocs.io/en/latest/))
- ReportLab generates PDF documents in memory via `BytesIO`, which Flask can serve directly as a file download without writing to disk ([ReportLab PyPI](https://pypi.org/project/reportlab/))
- Werkzeug's `generate_password_hash` / `check_password_hash` provides secure bcrypt-based password storage without additional dependencies

---

## Architecture

The system follows a four-layer architecture with strict dependency direction: the UI layer calls the Data Processing layer, which calls the ML layer, which reads from persisted model artifacts. The Database layer is accessed by the Data Processing, ML, and Report layers independently.

```mermaid
graph TD
    subgraph UI Layer
        A[Web Browser]
        B[Flask Routes / Jinja2 Templates]
    end

    subgraph Data Processing Layer
        C[InputValidator]
        D[Preprocessor]
        E[FeatureSelector]
    end

    subgraph ML Layer
        F[PredictionEngine]
        G[ModelTrainer]
        H[ModelEvaluator]
        I[Trained Pipeline Artifacts - joblib]
    end

    subgraph Report Layer
        J[ReportGenerator]
    end

    subgraph Database Layer
        K[(MySQL Database)]
        L[PatientRepository]
        M[PredictionRepository]
        N[UserRepository]
        O[ReportRepository]
        P[ModelLogRepository]
    end

    A -->|HTTP| B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> I
    F --> M
    G --> I
    G --> H
    H --> P
    B --> J
    J --> O
    L --> K
    M --> K
    N --> K
    O --> K
    P --> K
```

**Request flow for a prediction:**
1. User submits the patient data form (POST `/predict`)
2. `InputValidator` checks field presence and clinical range constraints
3. `Preprocessor` applies the saved scaler and encoder from the training pipeline
4. `FeatureSelector` applies the saved feature mask
5. `PredictionEngine` loads the selected model artifact and calls `predict` / `predict_proba`
6. Result is persisted via `PredictionRepository`
7. Flask route renders the results page; user may then request a PDF report

---

## Components and Interfaces

### 1. Flask Application (`app/`)

The application uses the Flask Application Factory pattern with Blueprints to keep concerns separated.

```
app/
├── __init__.py          # create_app() factory, extension init
├── config.py            # Config, DevelopmentConfig, ProductionConfig
├── extensions.py        # db (Flask-SQLAlchemy), login_manager, bcrypt
├── blueprints/
│   ├── auth/            # login, logout, register routes
│   ├── prediction/      # patient form, predict, results routes
│   ├── reports/         # report download routes
│   ├── dashboard/       # dashboard, admin views
│   └── admin/           # user management, model logs
├── models/              # SQLAlchemy ORM models
├── services/            # business logic (Preprocessor, PredictionEngine, etc.)
├── ml/                  # training scripts, model artifacts
│   └── artifacts/       # saved .joblib pipeline files
├── templates/           # Jinja2 HTML templates
└── static/              # CSS, JS, images
```

### 2. InputValidator

Validates raw form data before any processing occurs.

```python
class InputValidator:
    FIELD_RANGES = {
        "age": (1, 120),
        "total_bilirubin": (0.1, 75.0),
        "direct_bilirubin": (0.0, 20.0),
        "alkaline_phosphotase": (20, 2000),
        "alamine_aminotransferase": (1, 2000),
        "aspartate_aminotransferase": (1, 5000),
        "total_proteins": (2.0, 10.0),
        "albumin": (0.5, 6.0),
        "albumin_globulin_ratio": (0.1, 3.0),
    }
    GENDER_VALUES = {"Male", "Female"}

    def validate(self, form_data: dict) -> ValidationResult:
        """Returns ValidationResult(ok: bool, errors: dict[field, message])"""
```

### 3. Preprocessor

Wraps the scikit-learn preprocessing pipeline. The same `Pipeline` artifact used during training is loaded at startup and applied at inference time, guaranteeing identical transformations.

```python
class Preprocessor:
    def __init__(self, pipeline_path: str):
        self._pipeline = joblib.load(pipeline_path)  # ColumnTransformer

    def transform(self, raw_record: dict) -> np.ndarray:
        """Converts a raw patient dict to a normalized numpy array."""

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Used only during training. Fits and saves the pipeline."""
```

The preprocessing pipeline is a `ColumnTransformer` with:
- `MinMaxScaler` on all continuous numeric columns
- `OrdinalEncoder` on the `gender` column (Female=0, Male=1)
- Median/mode imputation via `SimpleImputer` before scaling

### 4. FeatureSelector

Applies the feature importance mask derived from the Random Forest model during training.

```python
class FeatureSelector:
    def __init__(self, mask_path: str):
        self._mask: list[str] = joblib.load(mask_path)  # list of selected column names

    def select(self, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
        """Applies the stored mask to retain only selected features."""

    def fit(self, rf_model, feature_names: list[str], threshold: float = 0.95) -> None:
        """Computes and saves the cumulative importance mask (training only)."""
```

### 5. PredictionEngine

Coordinates preprocessing, feature selection, and model inference.

```python
class PredictionEngine:
    SUPPORTED_ALGORITHMS = ["random_forest", "logistic_regression", "decision_tree", "svm"]
    DEFAULT_ALGORITHM = "random_forest"

    def predict(
        self,
        patient_data: dict,
        algorithm: str = DEFAULT_ALGORITHM
    ) -> PredictionResult:
        """
        Returns PredictionResult(
            label: str,          # "Liver Disease Detected" | "No Liver Disease Detected"
            probability: float,  # 0.0 – 1.0
            algorithm: str,
            timestamp: datetime
        )
        """
```

Each algorithm's trained pipeline is stored as a separate `.joblib` file:
- `artifacts/random_forest_pipeline.joblib`
- `artifacts/logistic_regression_pipeline.joblib`
- `artifacts/decision_tree_pipeline.joblib`
- `artifacts/svm_pipeline.joblib`

### 6. ModelTrainer and ModelEvaluator

```python
class ModelTrainer:
    def train_all(self, dataset_path: str) -> dict[str, TrainedModel]:
        """Trains all four algorithms, evaluates, and saves artifacts."""

class ModelEvaluator:
    def evaluate(self, model, X_test, y_test) -> EvaluationMetrics:
        """
        Returns EvaluationMetrics(
            accuracy, precision, recall, f1_score,
            confusion_matrix: ConfusionMatrix(tp, tn, fp, fn)
        )
        """
```

Training procedure:
1. Load dataset, drop duplicates
2. Impute missing values (median for numeric, mode for categorical)
3. Encode gender, apply MinMaxScaler
4. Stratified 80/20 train/test split
5. 5-fold cross-validation for each algorithm
6. Evaluate on held-out test set
7. Compute feature importance mask from Random Forest
8. Persist all four pipelines and the feature mask via `joblib`
9. Store metrics in `model_logs` table

### 7. ReportGenerator

Generates PDF reports in memory using ReportLab, served directly as a Flask response.

```python
class ReportGenerator:
    def generate(self, patient: Patient, result: PredictionResult) -> bytes:
        """
        Builds a PDF in a BytesIO buffer and returns raw bytes.
        Report sections: header, patient demographics, medical parameters,
        prediction result, probability score, algorithm used, timestamp.
        """

    def get_unique_report_id(self) -> str:
        """Returns a UUID4 string used as the report identifier."""
```

### 8. Repository Layer

Each repository encapsulates all SQL for its domain entity using parameterized queries via SQLAlchemy's ORM or `text()` with bound parameters.

| Repository | Key methods |
|---|---|
| `PatientRepository` | `save(patient)`, `find_by_id(id)` |
| `PredictionRepository` | `save(result)`, `find_by_patient(patient_id)`, `get_stats()` |
| `UserRepository` | `find_by_username(username)`, `increment_failed_logins(user_id)`, `lock_account(user_id)` |
| `ReportRepository` | `save(report)`, `find_by_id(report_id)`, `find_by_prediction(prediction_id)` |
| `ModelLogRepository` | `save(log)`, `get_latest_deployed()`, `get_all_versions()` |

---

## Data Models

### Database Schema

```sql
CREATE TABLE users (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    username    VARCHAR(80)  NOT NULL UNIQUE,
    password    VARCHAR(255) NOT NULL,  -- bcrypt hash
    role        ENUM('admin', 'user') NOT NULL DEFAULT 'user',
    status      ENUM('active', 'locked') NOT NULL DEFAULT 'active',
    failed_logins INT NOT NULL DEFAULT 0,
    created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE patients (
    id                          INT AUTO_INCREMENT PRIMARY KEY,
    age                         INT NOT NULL,
    gender                      ENUM('Male', 'Female') NOT NULL,
    total_bilirubin             FLOAT NOT NULL,
    direct_bilirubin            FLOAT NOT NULL,
    alkaline_phosphotase        INT NOT NULL,
    alamine_aminotransferase    INT NOT NULL,
    aspartate_aminotransferase  INT NOT NULL,
    total_proteins              FLOAT NOT NULL,
    albumin                     FLOAT NOT NULL,
    albumin_globulin_ratio      FLOAT NOT NULL,
    created_by                  INT NOT NULL,
    created_at                  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (created_by) REFERENCES users(id)
);

CREATE TABLE prediction_results (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    patient_id      INT NOT NULL,
    algorithm       VARCHAR(50) NOT NULL,
    label           VARCHAR(50) NOT NULL,
    probability     FLOAT NOT NULL,
    created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(id)
);

CREATE TABLE reports (
    id              VARCHAR(36) PRIMARY KEY,  -- UUID4
    prediction_id   INT NOT NULL,
    file_path       VARCHAR(500),             -- NULL if stored as BLOB
    created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (prediction_id) REFERENCES prediction_results(id)
);

CREATE TABLE model_logs (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    algorithm       VARCHAR(50) NOT NULL,
    accuracy        FLOAT NOT NULL,
    precision_score FLOAT NOT NULL,
    recall          FLOAT NOT NULL,
    f1_score        FLOAT NOT NULL,
    tp              INT NOT NULL,
    tn              INT NOT NULL,
    fp              INT NOT NULL,
    fn              INT NOT NULL,
    feature_set     TEXT NOT NULL,            -- JSON array of selected feature names
    trained_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    deployed        BOOLEAN NOT NULL DEFAULT FALSE
);
```

### SQLAlchemy ORM Models (Python)

```python
class User(db.Model, UserMixin):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.Enum("admin", "user"), nullable=False, default="user")
    status = db.Column(db.Enum("active", "locked"), nullable=False, default="active")
    failed_logins = db.Column(db.Integer, nullable=False, default=0)

class Patient(db.Model):
    __tablename__ = "patients"
    id = db.Column(db.Integer, primary_key=True)
    age = db.Column(db.Integer, nullable=False)
    gender = db.Column(db.Enum("Male", "Female"), nullable=False)
    total_bilirubin = db.Column(db.Float, nullable=False)
    direct_bilirubin = db.Column(db.Float, nullable=False)
    alkaline_phosphotase = db.Column(db.Integer, nullable=False)
    alamine_aminotransferase = db.Column(db.Integer, nullable=False)
    aspartate_aminotransferase = db.Column(db.Integer, nullable=False)
    total_proteins = db.Column(db.Float, nullable=False)
    albumin = db.Column(db.Float, nullable=False)
    albumin_globulin_ratio = db.Column(db.Float, nullable=False)
    created_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

class PredictionResult(db.Model):
    __tablename__ = "prediction_results"
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)
    algorithm = db.Column(db.String(50), nullable=False)
    label = db.Column(db.String(50), nullable=False)
    probability = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

class Report(db.Model):
    __tablename__ = "reports"
    id = db.Column(db.String(36), primary_key=True)  # UUID4
    prediction_id = db.Column(db.Integer, db.ForeignKey("prediction_results.id"), nullable=False)
    file_path = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

class ModelLog(db.Model):
    __tablename__ = "model_logs"
    id = db.Column(db.Integer, primary_key=True)
    algorithm = db.Column(db.String(50), nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    precision_score = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1_score = db.Column(db.Float, nullable=False)
    tp = db.Column(db.Integer, nullable=False)
    tn = db.Column(db.Integer, nullable=False)
    fp = db.Column(db.Integer, nullable=False)
    fn = db.Column(db.Integer, nullable=False)
    feature_set = db.Column(db.Text, nullable=False)  # JSON
    trained_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    deployed = db.Column(db.Boolean, nullable=False, default=False)
```

### Python Data Transfer Objects

```python
@dataclass
class ValidationResult:
    ok: bool
    errors: dict[str, str]  # field_name -> error message

@dataclass
class PredictionResult:
    label: str           # "Liver Disease Detected" | "No Liver Disease Detected"
    probability: float   # 0.0 – 1.0
    algorithm: str
    timestamp: datetime

@dataclass
class EvaluationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    tp: int
    tn: int
    fp: int
    fn: int
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Preprocessing produces no null values

*For any* patient record with any combination of present and missing numeric/categorical fields, after the Preprocessor transforms the record, the resulting array SHALL contain no null or NaN values.

**Validates: Requirements 2.6**

---

### Property 2: Min-max normalization bounds

*For any* patient record with valid numeric field values, after the Preprocessor applies min-max normalization, every continuous numeric feature in the output SHALL fall within the closed interval [0, 1].

**Validates: Requirements 2.4**

---

### Property 3: Gender encoding is binary

*For any* patient record where gender is "Male" or "Female", after preprocessing the gender field SHALL be encoded as exactly 1 (Male) or 0 (Female) — no other values are permitted.

**Validates: Requirements 2.5**

---

### Property 4: Prediction label is always one of two valid values

*For any* valid preprocessed patient feature vector and any supported algorithm, the `PredictionEngine.predict()` method SHALL return a label that is exactly one of "Liver Disease Detected" or "No Liver Disease Detected".

**Validates: Requirements 4.4**

---

### Property 5: Probability score is within [0.0, 1.0]

*For any* valid preprocessed patient feature vector and any supported algorithm, the probability score returned by `PredictionEngine.predict()` SHALL be a float value in the closed interval [0.0, 1.0].

**Validates: Requirements 4.4**

---

### Property 6: Feature selection mask is consistent at inference

*For any* patient record processed at inference time, the set of features selected by `FeatureSelector.select()` SHALL be identical to the feature set that was selected and logged during the most recent training cycle.

**Validates: Requirements 3.4**

---

### Property 7: Input validation rejects out-of-range values

*For any* patient record where at least one numeric field contains a value outside its defined clinical range, `InputValidator.validate()` SHALL return a `ValidationResult` with `ok=False` and a non-empty `errors` dict containing an entry for every invalid field.

**Validates: Requirements 1.2, 1.3**

---

### Property 8: Input validation accepts all in-range records

*For any* patient record where all fields are present and all numeric values fall within their defined clinical ranges and gender is "Male" or "Female", `InputValidator.validate()` SHALL return a `ValidationResult` with `ok=True` and an empty `errors` dict.

**Validates: Requirements 1.2**

---

### Property 9: Report contains all required fields

*For any* patient record and prediction result, the PDF bytes produced by `ReportGenerator.generate()` SHALL, when decoded as text, contain the patient's age, gender, all ten medical parameter values, the prediction label, the probability score, the algorithm name, and a timestamp.

**Validates: Requirements 6.1**

---

### Property 10: Cumulative feature importance threshold

*For any* trained Random Forest model, the features retained by `FeatureSelector.fit()` SHALL have a cumulative importance score of at least 0.95 (95%) of the total feature importance across all features.

**Validates: Requirements 3.2**

---

## Error Handling

### Validation Errors (HTTP 400)

`InputValidator` returns field-level errors. The Flask route renders the form again with error messages inline, preserving all valid field values already entered. No data is written to the database.

### Authentication Errors (HTTP 401 / redirect)

Flask-Login's `@login_required` redirects unauthenticated requests to `/auth/login`. Failed login attempts increment `users.failed_logins`; at 5 consecutive failures the account status is set to `locked` and an admin notification is logged.

### Authorization Errors (HTTP 403)

A custom `role_required(role)` decorator checks `current_user.role`. Unauthorized access returns a 403 page without exposing route details.

### ML Model Errors

At application startup, `create_app()` verifies that all four `.joblib` artifact files exist and are loadable. If any artifact is missing or corrupted, the application raises a `RuntimeError` and refuses to start (logged as CRITICAL). During a live prediction request, if model loading fails unexpectedly, the route catches the exception, logs it with a reference code, and returns a 500 error page with the reference code — no stack trace is exposed to the user.

### Database Errors

All repository methods wrap database calls in try/except blocks. On `OperationalError` (connection failure), the route returns a 503 service-unavailable page and logs the failure with a timestamp. On other database errors, a 500 error page is returned with a reference code.

### Report Generation Errors

If `ReportGenerator.generate()` raises an exception, the failure is caught by the route, logged with an error code to the database (`reports` table failure event), and a user-facing error message is displayed. The prediction result remains accessible even if report generation fails.

### Global Error Handlers

```python
@app.errorhandler(404)
def not_found(e): ...

@app.errorhandler(500)
def internal_error(e):
    # log full traceback to application log
    # return user-facing page with reference code only
    ...

@app.errorhandler(503)
def service_unavailable(e): ...
```

All errors are logged with ISO 8601 timestamps using Python's `logging` module configured to write to a persistent log file.

---

## Testing Strategy

### Unit Tests (pytest)

Unit tests cover specific examples, edge cases, and error conditions for each component in isolation. External dependencies (database, file system) are mocked.

**InputValidator tests:**
- Valid record with all fields in range → `ok=True`
- Record with age=0 → `ok=False`, error on `age`
- Record with age=121 → `ok=False`, error on `age`
- Record with gender="Unknown" → `ok=False`, error on `gender`
- Record with missing field → `ok=False`, error on missing field
- Record with multiple invalid fields → errors dict contains all invalid fields

**Preprocessor tests:**
- Record with no missing values → output has no NaN
- Record with missing numeric value → imputed with training median
- Record with missing gender → imputed with training mode
- Gender "Male" → encoded as 1; "Female" → encoded as 0
- All continuous outputs in [0, 1] after normalization

**PredictionEngine tests:**
- Valid input with default algorithm → returns valid `PredictionResult`
- Valid input with each of the four algorithms → returns valid result
- Invalid algorithm name → raises `ValueError`
- Missing model artifact → raises `ModelNotFoundError`

**ReportGenerator tests:**
- Generated PDF bytes are non-empty
- PDF content contains patient age, gender, prediction label
- Each call produces a unique report ID

**FeatureSelector tests:**
- Cumulative importance of selected features ≥ 0.95
- Inference mask matches training mask

### Property-Based Tests (Hypothesis)

Property-based tests use [Hypothesis](https://hypothesis.readthedocs.io/) with a minimum of 100 iterations per property. Each test is tagged with its design property reference.

**Feature: liver-disease-prediction, Property 1: Preprocessing produces no null values**
- Generator: patient records with random combinations of present/missing fields
- Assertion: `np.isnan(output).sum() == 0`

**Feature: liver-disease-prediction, Property 2: Min-max normalization bounds**
- Generator: patient records with valid numeric values across the full clinical range
- Assertion: all continuous features in output are in [0.0, 1.0]

**Feature: liver-disease-prediction, Property 3: Gender encoding is binary**
- Generator: patient records with gender drawn from {"Male", "Female"}
- Assertion: encoded gender value is exactly 0 or 1

**Feature: liver-disease-prediction, Property 4: Prediction label is always one of two valid values**
- Generator: valid preprocessed feature vectors, algorithm drawn from the four supported values
- Assertion: `label in {"Liver Disease Detected", "No Liver Disease Detected"}`

**Feature: liver-disease-prediction, Property 5: Probability score is within [0.0, 1.0]**
- Generator: valid preprocessed feature vectors
- Assertion: `0.0 <= probability <= 1.0`
- Note: Properties 4 and 5 are tested together in a single parameterized test since they share the same generator

**Feature: liver-disease-prediction, Property 7: Input validation rejects out-of-range values**
- Generator: patient records with at least one field set to a value outside its clinical range
- Assertion: `result.ok == False` and `len(result.errors) >= 1` and every out-of-range field appears in `result.errors`

**Feature: liver-disease-prediction, Property 8: Input validation accepts all in-range records**
- Generator: patient records with all fields within valid ranges
- Assertion: `result.ok == True` and `result.errors == {}`

**Feature: liver-disease-prediction, Property 9: Report contains all required fields**
- Generator: random patient records and prediction results
- Assertion: decoded PDF text contains age, gender, all parameter values, label, probability, algorithm, timestamp

**Feature: liver-disease-prediction, Property 10: Cumulative feature importance threshold**
- This is verified once during training (not a randomized test); a unit test asserts the threshold post-training

### Integration Tests

Integration tests run against a test MySQL database (populated with fixtures) and verify end-to-end flows:

- POST `/predict` with valid data → 200, prediction stored in DB
- POST `/predict` with invalid data → 400, no DB write
- GET `/reports/<id>/download` → 200, PDF content-type header
- GET `/auth/login` with valid credentials → redirect to dashboard
- GET `/auth/login` with invalid credentials → 401, failed_logins incremented
- GET `/dashboard` unauthenticated → redirect to login
- GET `/admin/model-logs` as standard user → 403

### Test Configuration

```
tests/
├── unit/
│   ├── test_input_validator.py
│   ├── test_preprocessor.py
│   ├── test_prediction_engine.py
│   ├── test_report_generator.py
│   └── test_feature_selector.py
├── property/
│   ├── test_preprocessor_properties.py
│   ├── test_prediction_engine_properties.py
│   ├── test_input_validator_properties.py
│   └── test_report_generator_properties.py
└── integration/
    ├── test_prediction_flow.py
    ├── test_auth_flow.py
    └── test_report_flow.py
```

Hypothesis settings for all property tests:
```python
from hypothesis import settings, HealthCheck

@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
```
