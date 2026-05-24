# Implementation Plan: Liver Disease Prediction System

## Overview

Implement a Flask web application with an Application Factory pattern, scikit-learn ML pipeline, MySQL/SQLAlchemy persistence, Flask-Login authentication, and ReportLab PDF generation. Tasks are ordered so each step builds on the previous, ending with full integration. All four ML algorithms (Logistic Regression, Decision Tree, Random Forest, SVM) are supported; Random Forest is the default.

## Tasks

- [x] 1. Project scaffolding and configuration
  - Create the directory structure: `app/`, `app/blueprints/` (auth, prediction, reports, dashboard, admin), `app/models/`, `app/services/`, `app/ml/artifacts/`, `app/templates/`, `app/static/`, `tests/unit/`, `tests/property/`, `tests/integration/`
  - Create `app/config.py` with `Config`, `DevelopmentConfig`, and `ProductionConfig` classes; read `SECRET_KEY`, `SQLALCHEMY_DATABASE_URI`, and `ARTIFACT_DIR` from environment variables
  - Create `app/extensions.py` initialising `db` (Flask-SQLAlchemy), `login_manager`, and `bcrypt` as module-level objects (not bound to an app yet)
  - Create `app/__init__.py` with the `create_app(config_name)` factory: initialise extensions, register blueprints, register global error handlers (404, 500, 503)
  - Create `requirements.txt` pinning: Flask, Flask-SQLAlchemy, Flask-Login, Flask-Bcrypt, PyMySQL, scikit-learn, pandas, numpy, joblib, ReportLab, Hypothesis, pytest, pytest-flask
  - _Requirements: 10.1, 10.2, 10.5_

- [x] 2. Database models and schema
  - [x] 2.1 Implement SQLAlchemy ORM models in `app/models/`
    - Create `User` (with `UserMixin`), `Patient`, `PredictionResult`, `Report`, and `ModelLog` models exactly matching the schema in the design document
    - Add `__repr__` methods for debuggability
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [x] 2.2 Create database migration / init script
    - Write `app/ml/init_db.py` (or a Flask CLI command `flask init-db`) that calls `db.create_all()` and creates the five tables
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [ ]* 2.3 Write unit tests for ORM models
    - Test that each model can be instantiated with valid data and persisted to an in-memory SQLite test database
    - Test foreign-key relationships (Patient → User, PredictionResult → Patient, Report → PredictionResult)
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

- [x] 3. Repository layer
  - [x] 3.1 Implement `PatientRepository`, `PredictionRepository`, `UserRepository`, `ReportRepository`, and `ModelLogRepository` in `app/services/repositories.py`
    - Each repository uses SQLAlchemy ORM or `text()` with bound parameters — no raw string interpolation
    - Implement all key methods listed in the design: `save`, `find_by_id`, `find_by_patient`, `get_stats`, `find_by_username`, `increment_failed_logins`, `lock_account`, `find_by_prediction`, `get_latest_deployed`, `get_all_versions`
    - Wrap all DB calls in try/except; re-raise as domain exceptions (`RepositoryError`)
    - _Requirements: 9.6, 9.1, 9.2, 9.3, 9.4, 9.5_

  - [ ]* 3.2 Write unit tests for repository layer
    - Mock the SQLAlchemy session; test that each method constructs the correct query and handles `OperationalError` by raising `RepositoryError`
    - _Requirements: 9.6_

- [x] 4. InputValidator
  - [x] 4.1 Implement `InputValidator` in `app/services/input_validator.py`
    - Define `FIELD_RANGES` and `GENDER_VALUES` as class-level constants matching the design
    - `validate(form_data)` checks all required fields are present, age is an integer in [1, 120], gender is "Male" or "Female", and all numeric fields are within their clinical ranges
    - Return `ValidationResult(ok, errors)` dataclass; never clear valid fields
    - _Requirements: 1.1, 1.2, 1.3, 1.5, 1.6_

  - [ ]* 4.2 Write unit tests for `InputValidator`
    - Valid record → `ok=True`; age=0 → error on `age`; age=121 → error on `age`; gender="Unknown" → error on `gender`; missing field → error on that field; multiple invalid fields → all appear in errors dict
    - _Requirements: 1.2, 1.3_

  - [ ]* 4.3 Write property test for `InputValidator` — Property 7: Input validation rejects out-of-range values
    - **Property 7: Input validation rejects out-of-range values**
    - Generator: patient records with at least one field set outside its clinical range
    - Assertion: `result.ok == False` and every out-of-range field appears in `result.errors`
    - **Validates: Requirements 1.2, 1.3**
    - _File: `tests/property/test_input_validator_properties.py`_

  - [ ]* 4.4 Write property test for `InputValidator` — Property 8: Input validation accepts all in-range records
    - **Property 8: Input validation accepts all in-range records**
    - Generator: patient records with all fields within valid ranges and gender in {"Male", "Female"}
    - Assertion: `result.ok == True` and `result.errors == {}`
    - **Validates: Requirements 1.2**
    - _File: `tests/property/test_input_validator_properties.py`_

- [x] 5. Preprocessor
  - [x] 5.1 Implement `Preprocessor` in `app/services/preprocessor.py`
    - `fit_transform(df)`: build a `ColumnTransformer` with `SimpleImputer` (median for numeric, most_frequent for gender) → `MinMaxScaler` on numeric columns → `OrdinalEncoder` (Female=0, Male=1) on gender; fit on training data and persist with `joblib.dump`
    - `transform(raw_record)`: load the saved pipeline artifact and apply it to a single patient dict, returning a numpy array with no NaN values
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [ ]* 5.2 Write unit tests for `Preprocessor`
    - Record with no missing values → output has no NaN; record with missing numeric → imputed with median; missing gender → imputed with mode; "Male" → 1, "Female" → 0; all continuous outputs in [0, 1]
    - _Requirements: 2.1, 2.2, 2.4, 2.5_

  - [ ]* 5.3 Write property test for `Preprocessor` — Property 1: Preprocessing produces no null values
    - **Property 1: Preprocessing produces no null values**
    - Generator: patient records with random combinations of present/missing numeric and categorical fields
    - Assertion: `np.isnan(output).sum() == 0`
    - **Validates: Requirements 2.6**
    - _File: `tests/property/test_preprocessor_properties.py`_

  - [ ]* 5.4 Write property test for `Preprocessor` — Property 2: Min-max normalization bounds
    - **Property 2: Min-max normalization bounds**
    - Generator: patient records with valid numeric values across the full clinical range
    - Assertion: every continuous feature in output is in [0.0, 1.0]
    - **Validates: Requirements 2.4**
    - _File: `tests/property/test_preprocessor_properties.py`_

  - [ ]* 5.5 Write property test for `Preprocessor` — Property 3: Gender encoding is binary
    - **Property 3: Gender encoding is binary**
    - Generator: patient records with gender drawn from {"Male", "Female"}
    - Assertion: encoded gender value is exactly 0 or 1
    - **Validates: Requirements 2.5**
    - _File: `tests/property/test_preprocessor_properties.py`_

- [x] 6. FeatureSelector
  - [x] 6.1 Implement `FeatureSelector` in `app/services/feature_selector.py`
    - `fit(rf_model, feature_names, threshold=0.95)`: compute cumulative feature importances from the trained Random Forest, retain features until cumulative importance ≥ 0.95, persist the mask list with `joblib.dump`
    - `select(X, feature_names)`: load the saved mask and apply it to filter columns
    - _Requirements: 3.1, 3.2, 3.3, 3.4_

  - [ ]* 6.2 Write unit tests for `FeatureSelector`
    - Cumulative importance of selected features ≥ 0.95; inference mask matches training mask
    - _Requirements: 3.2, 3.4_

  - [ ]* 6.3 Write property test for `FeatureSelector` — Property 10: Cumulative feature importance threshold
    - **Property 10: Cumulative feature importance threshold**
    - Assert that after `fit()`, the sum of importances for selected features is ≥ 0.95 of total importance (verified once post-training, not randomized)
    - **Validates: Requirements 3.2**
    - _File: `tests/property/test_preprocessor_properties.py`_

- [x] 7. Checkpoint — core data pipeline
  - Ensure all tests pass for tasks 2–6. Run `pytest tests/unit/ tests/property/ -v`. Ask the user if any questions arise before continuing.

- [x] 8. ModelTrainer and ModelEvaluator
  - [x] 8.1 Implement `ModelEvaluator` in `app/ml/evaluator.py`
    - `evaluate(model, X_test, y_test)` computes accuracy, precision, recall, F1-score, and confusion matrix (TP, TN, FP, FN) using scikit-learn metrics
    - Returns `EvaluationMetrics` dataclass
    - _Requirements: 5.1_

  - [x] 8.2 Implement `ModelTrainer` in `app/ml/trainer.py`
    - `train_all(dataset_path)`: load dataset CSV, drop duplicates, run `Preprocessor.fit_transform`, stratified 80/20 split, 5-fold cross-validation for each of the four algorithms, evaluate on held-out test set, compute feature importance mask via `FeatureSelector.fit`, persist all four pipelines as `.joblib` files in `app/ml/artifacts/`, store metrics in `model_logs` via `ModelLogRepository`, mark the highest-accuracy model as deployed
    - Log the feature set with timestamp to the database after each training cycle
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 3.3_

  - [ ]* 8.3 Write unit tests for `ModelEvaluator`
    - Mock predictions; verify accuracy, precision, recall, F1, and confusion matrix values match expected calculations
    - _Requirements: 5.1_

  - [ ]* 8.4 Write unit tests for `ModelTrainer`
    - Use a small synthetic dataset; verify all four `.joblib` artifacts are created; verify `ModelLogRepository.save` is called four times; verify the highest-accuracy model has `deployed=True`
    - _Requirements: 5.2, 5.5_

- [x] 9. PredictionEngine
  - [x] 9.1 Implement `PredictionEngine` in `app/services/prediction_engine.py`
    - At construction, verify all four `.joblib` artifact files exist and are loadable; raise `RuntimeError` (logged as CRITICAL) if any are missing or corrupted
    - `predict(patient_data, algorithm=DEFAULT_ALGORITHM)`: run `Preprocessor.transform` → `FeatureSelector.select` → load the selected model artifact → call `predict` and `predict_proba` → return `PredictionResult(label, probability, algorithm, timestamp)`
    - Label must be exactly "Liver Disease Detected" or "No Liver Disease Detected"
    - Raise `ValueError` for unsupported algorithm names
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 10.4_

  - [ ]* 9.2 Write unit tests for `PredictionEngine`
    - Valid input with default algorithm → valid `PredictionResult`; each of the four algorithms → valid result; invalid algorithm name → `ValueError`; missing artifact → `ModelNotFoundError`
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [ ]* 9.3 Write property tests for `PredictionEngine` — Properties 4 and 5: Label and probability bounds
    - **Property 4: Prediction label is always one of two valid values**
    - **Property 5: Probability score is within [0.0, 1.0]**
    - Generator: valid preprocessed feature vectors; algorithm drawn from the four supported values
    - Assertions: `label in {"Liver Disease Detected", "No Liver Disease Detected"}` and `0.0 <= probability <= 1.0`
    - **Validates: Requirements 4.4**
    - _File: `tests/property/test_prediction_engine_properties.py`_

- [x] 10. ReportGenerator
  - [x] 10.1 Implement `ReportGenerator` in `app/services/report_generator.py`
    - `get_unique_report_id()`: returns a UUID4 string
    - `generate(patient, result)`: build a PDF in a `BytesIO` buffer using ReportLab; include header, patient demographics, all ten medical parameter values, prediction label, probability score, algorithm used, and generation timestamp; return raw bytes
    - _Requirements: 6.1, 6.2, 6.4_

  - [ ]* 10.2 Write unit tests for `ReportGenerator`
    - Generated PDF bytes are non-empty; decoded text contains patient age, gender, prediction label; each call produces a unique report ID
    - _Requirements: 6.1, 6.4_

  - [ ]* 10.3 Write property test for `ReportGenerator` — Property 9: Report contains all required fields
    - **Property 9: Report contains all required fields**
    - Generator: random patient records and prediction results
    - Assertion: decoded PDF text contains age, gender, all ten parameter values, prediction label, probability score, algorithm name, and a timestamp
    - **Validates: Requirements 6.1**
    - _File: `tests/property/test_report_generator_properties.py`_

- [x] 11. Checkpoint — ML and report layer
  - Ensure all tests pass for tasks 8–10. Run `pytest tests/unit/ tests/property/ -v`. Ask the user if any questions arise before continuing.

- [x] 12. Authentication blueprint
  - [x] 12.1 Implement the `auth` blueprint in `app/blueprints/auth/`
    - Routes: `GET /auth/login`, `POST /auth/login`, `GET /auth/logout`, `GET /auth/register` (admin-only)
    - `POST /auth/login`: look up user via `UserRepository.find_by_username`; verify password with `bcrypt.check_password_hash`; on success call `login_user` and redirect to dashboard; on failure increment `failed_logins` via `UserRepository.increment_failed_logins`; if `failed_logins >= 5` call `UserRepository.lock_account` and log the event
    - `GET /auth/logout`: call `logout_user()` and redirect to login
    - Implement `role_required(role)` decorator in `app/blueprints/auth/decorators.py`
    - Configure `login_manager.user_loader` to load `User` by ID via `UserRepository`
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6_

  - [x] 12.2 Configure session timeout
    - Set `PERMANENT_SESSION_LIFETIME = timedelta(minutes=30)` in `Config`; call `session.modified = True` on each authenticated request via a `before_request` hook to reset the timer
    - _Requirements: 7.6_

  - [ ]* 12.3 Write unit tests for auth blueprint
    - Valid credentials → redirect to dashboard; invalid credentials → 401, `failed_logins` incremented; 5th failure → account locked; unauthenticated access to protected route → redirect to login; standard user accessing admin route → 403
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

- [x] 13. Prediction blueprint
  - [x] 13.1 Implement the `prediction` blueprint in `app/blueprints/prediction/`
    - Routes: `GET /predict` (render patient form), `POST /predict` (process prediction)
    - `POST /predict`: call `InputValidator.validate`; on failure re-render form with field-level errors preserving valid values; on success save patient via `PatientRepository.save`, call `PredictionEngine.predict`, save result via `PredictionRepository.save`, redirect to results page
    - `GET /predict/results/<prediction_id>`: render results page showing label, probability score, and algorithm; offer report download link
    - Protect all routes with `@login_required`
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 8.2_

  - [ ]* 13.2 Write unit tests for prediction blueprint
    - POST with valid data → 302 redirect to results; POST with invalid data → 400, no DB write; results page renders label and probability
    - _Requirements: 1.2, 1.3, 4.4_

- [x] 14. Reports blueprint
  - [x] 14.1 Implement the `reports` blueprint in `app/blueprints/reports/`
    - Route: `GET /reports/<report_id>/download`
    - Look up report via `ReportRepository.find_by_id`; if not found return 404; call `ReportGenerator.generate` with the associated patient and prediction; return a Flask `Response` with `Content-Type: application/pdf` and `Content-Disposition: attachment`
    - On `ReportGenerator` exception: log failure with error code to database, display user-facing error message (no stack trace)
    - Protect route with `@login_required`
    - _Requirements: 6.2, 6.3, 6.4, 6.5_

  - [ ]* 14.2 Write unit tests for reports blueprint
    - Valid report ID → 200 with PDF content-type; unknown report ID → 404; generator failure → error message displayed, failure logged
    - _Requirements: 6.3, 6.5_

- [x] 15. Dashboard and admin blueprints
  - [x] 15.1 Implement the `dashboard` blueprint in `app/blueprints/dashboard/`
    - Route: `GET /dashboard`
    - Call `PredictionRepository.get_stats()` to retrieve total predictions, positive count, negative count, and per-algorithm breakdown; render dashboard template within 3 seconds
    - Protect with `@login_required`
    - _Requirements: 8.1, 8.5_

  - [x] 15.2 Implement the `admin` blueprint in `app/blueprints/admin/`
    - Routes: `GET /admin/model-logs`, `GET /admin/users`, `POST /admin/users/<id>/lock`, `POST /admin/users/<id>/unlock`
    - `GET /admin/model-logs`: retrieve all model versions via `ModelLogRepository.get_all_versions()`; render confusion matrix data and per-algorithm metrics
    - `GET /admin/users`: list all users with status and failed-login counts
    - Protect all routes with `@login_required` and `@role_required("admin")`
    - _Requirements: 7.5, 8.3, 8.4_

  - [ ]* 15.3 Write unit tests for dashboard and admin blueprints
    - Dashboard loads stats and renders within expected structure; admin model-logs accessible to admin, returns 403 for standard user; admin users list accessible to admin only
    - _Requirements: 7.5, 8.1, 8.3, 8.4_

- [x] 16. Jinja2 templates and static assets
  - Create base template `app/templates/base.html` with navigation, flash message display, and Bootstrap (or equivalent) CSS link
  - Create templates for: login, patient form (with field-level error display), results page, dashboard, admin model-logs, admin users, error pages (404, 500, 503)
  - Patient form template must re-populate valid field values when validation errors are returned
  - _Requirements: 1.3, 8.1, 8.2, 8.3, 8.4, 10.1_

- [x] 17. Global error handlers and logging
  - Register `@app.errorhandler(404)`, `@app.errorhandler(500)`, and `@app.errorhandler(503)` in `create_app()`
  - 500 handler: log full traceback with ISO 8601 timestamp to the application log file; return user-facing page with a reference code only (no stack trace)
  - 503 handler: display service-unavailable message; log DB connectivity failure with timestamp
  - Configure Python `logging` in `create_app()` to write to a persistent log file at INFO level (DEBUG in development); all prediction requests, authentication events, and errors are logged
  - _Requirements: 10.1, 10.2, 10.3, 10.5_

- [x] 18. Checkpoint — web layer
  - Ensure all tests pass for tasks 12–17. Run `pytest tests/unit/ -v`. Ask the user if any questions arise before continuing.

- [ ] 19. Integration tests
  - [ ]* 19.1 Write integration tests for the prediction flow
    - `POST /predict` with valid data → 200/302, prediction stored in DB; `POST /predict` with invalid data → 400, no DB write
    - _File: `tests/integration/test_prediction_flow.py`_
    - _Requirements: 1.2, 1.4, 4.5_

  - [ ]* 19.2 Write integration tests for the authentication flow
    - `POST /auth/login` with valid credentials → redirect to dashboard; invalid credentials → 401, `failed_logins` incremented; `GET /dashboard` unauthenticated → redirect to login; `GET /admin/model-logs` as standard user → 403
    - _File: `tests/integration/test_auth_flow.py`_
    - _Requirements: 7.1, 7.2, 7.3, 7.5_

  - [ ]* 19.3 Write integration tests for the report flow
    - `GET /reports/<id>/download` → 200 with `Content-Type: application/pdf`
    - _File: `tests/integration/test_report_flow.py`_
    - _Requirements: 6.2, 6.3_

- [x] 20. Property 6: Feature selection mask consistency at inference
  - [ ]* 20.1 Write property test for `FeatureSelector` — Property 6: Feature selection mask is consistent at inference
    - **Property 6: Feature selection mask is consistent at inference**
    - For any patient record processed at inference time, the features selected by `FeatureSelector.select()` are identical to the feature set logged during the most recent training cycle
    - Assertion: `set(selected_features) == set(logged_feature_set)`
    - **Validates: Requirements 3.4**
    - _File: `tests/property/test_preprocessor_properties.py`_

- [x] 21. Final wiring and startup validation
  - [x] 21.1 Wire `PredictionEngine` startup check into `create_app()`
    - In `create_app()`, after registering blueprints, instantiate `PredictionEngine`; if any `.joblib` artifact is missing or unloadable, raise `RuntimeError` and log CRITICAL — the app must not start
    - _Requirements: 10.4_

  - [x] 21.2 Wire `ModelTrainer` as a Flask CLI command
    - Register `flask train-models` CLI command that calls `ModelTrainer.train_all(dataset_path)` and prints a summary of evaluation metrics
    - _Requirements: 5.1, 5.2_

  - [x] 21.3 Verify end-to-end request flow
    - Write a smoke-test script (or pytest fixture) that starts the Flask test client, logs in, submits a valid patient form, checks the results page, and downloads the PDF report — all assertions pass
    - _Requirements: 1.4, 4.5, 6.2_

- [x] 22. Final checkpoint — full test suite
  - Run the complete test suite: `pytest tests/ -v --tb=short`
  - Ensure all non-optional tests pass and no regressions exist
  - Ask the user if any questions arise before considering the implementation complete.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints (tasks 7, 11, 18, 22) ensure incremental validation at each layer boundary
- Property tests use Hypothesis with `@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])`
- Unit tests mock external dependencies (DB, filesystem); integration tests use a dedicated test MySQL database populated with fixtures
- All DB interactions must use parameterized queries (SQLAlchemy ORM or `text()` with bound parameters) — never raw string interpolation
- The scikit-learn `Pipeline` artifact bundles preprocessing and model steps together to eliminate training-serving skew
