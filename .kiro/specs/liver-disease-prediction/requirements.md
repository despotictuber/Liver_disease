# Requirements Document

## Introduction

The Liver Disease Prediction System is a machine learning-powered web application that assists healthcare professionals in early detection of liver-related diseases. The system accepts patient medical parameters (such as bilirubin levels, enzyme values, and protein ratios), preprocesses the data, applies trained machine learning models, and returns a prediction result along with a downloadable report. The system targets clinical and diagnostic settings where rapid, data-driven decision support can reduce reliance on time-consuming manual interpretation.

---

## Glossary

- **System**: The Liver Disease Prediction System as a whole.
- **User**: A healthcare professional (doctor, nurse, or lab technician) interacting with the system via the web interface.
- **Patient**: The individual whose medical data is being entered and analyzed.
- **Dataset**: The collection of labeled liver patient records used to train and evaluate machine learning models (sourced from UCI ML Repository / Kaggle).
- **Preprocessor**: The component responsible for cleaning, normalizing, and encoding raw input data before it is passed to the ML Model.
- **Feature_Selector**: The component that identifies and retains the most predictive medical attributes from the preprocessed data.
- **ML_Model**: The trained machine learning model (Logistic Regression, Decision Tree, Random Forest, or SVM) that produces a prediction.
- **Prediction_Engine**: The component that coordinates preprocessing, feature selection, and model inference to produce a final prediction result.
- **Prediction_Result**: A binary classification output (liver disease present / not present) accompanied by a probability score.
- **Report_Generator**: The component that compiles patient data, prediction results, and model metadata into a structured report.
- **Model_Evaluator**: The component that computes accuracy, precision, recall, F1-score, and confusion matrix metrics for each trained model.
- **Database**: The persistent storage layer (MySQL) holding patient records, prediction results, user accounts, and model logs.
- **Admin**: A privileged user responsible for managing user accounts and monitoring system health.

---

## Requirements

### Requirement 1: Patient Data Entry

**User Story:** As a healthcare professional, I want to enter patient medical parameters through a web form, so that I can submit data for liver disease prediction without manual scripting or file uploads.

#### Acceptance Criteria

1. THE System SHALL provide a web form that accepts the following patient attributes: Age, Gender, Total Bilirubin, Direct Bilirubin, Alkaline Phosphotase, Alamine Aminotransferase, Aspartate Aminotransferase, Total Proteins, Albumin, and Albumin-Globulin Ratio.
2. WHEN a User submits the patient data form, THE System SHALL validate that all required fields are present and contain values within clinically plausible ranges before forwarding data to the Prediction_Engine.
3. IF a required field is missing or contains a value outside the accepted range, THEN THE System SHALL display a field-level error message identifying the invalid field and the expected range, without clearing other valid field values.
4. WHEN a User submits valid patient data, THE System SHALL persist the patient record to the Database before invoking the Prediction_Engine.
5. THE System SHALL accept Gender as a categorical value of either "Male" or "Female".
6. THE System SHALL accept Age as an integer value between 1 and 120 inclusive.

---

### Requirement 2: Data Preprocessing

**User Story:** As a data pipeline operator, I want submitted patient data to be automatically cleaned and normalized, so that the ML Model receives consistent, well-formed input regardless of raw data quality.

#### Acceptance Criteria

1. WHEN patient data is received by the Preprocessor, THE Preprocessor SHALL replace any missing numeric values with the median value computed from the training dataset for that attribute.
2. WHEN patient data is received by the Preprocessor, THE Preprocessor SHALL replace any missing categorical values with the mode value computed from the training dataset for that attribute.
3. THE Preprocessor SHALL remove duplicate patient records before model training is performed.
4. THE Preprocessor SHALL apply min-max normalization to all continuous numeric attributes so that each attribute value falls within the range [0, 1].
5. THE Preprocessor SHALL encode the Gender attribute as a binary numeric value (0 for Female, 1 for Male) before passing data to the Feature_Selector.
6. WHEN preprocessing is complete, THE Preprocessor SHALL produce a transformed data record that contains no null or missing values.

---

### Requirement 3: Feature Selection

**User Story:** As a machine learning engineer, I want the system to automatically select the most predictive medical attributes, so that model accuracy is maximized and irrelevant features do not degrade performance.

#### Acceptance Criteria

1. THE Feature_Selector SHALL evaluate feature importance scores for all available attributes using the trained Random Forest model's feature importance output.
2. THE Feature_Selector SHALL retain only the attributes whose cumulative importance accounts for at least 95% of total feature importance.
3. WHEN the selected feature set changes between model retraining cycles, THE System SHALL log the updated feature set with a timestamp to the Database.
4. THE Feature_Selector SHALL apply the same feature selection mask used during training when processing new patient data at inference time.

---

### Requirement 4: Machine Learning Prediction

**User Story:** As a healthcare professional, I want the system to apply a trained machine learning model to patient data, so that I receive an accurate prediction of liver disease risk.

#### Acceptance Criteria

1. THE Prediction_Engine SHALL support the following four algorithms: Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
2. WHEN a prediction request is received, THE Prediction_Engine SHALL use the Random Forest model as the default algorithm, given its highest validated accuracy of 89%.
3. WHERE a User selects an alternative algorithm, THE Prediction_Engine SHALL use the selected algorithm to generate the Prediction_Result.
4. WHEN the Prediction_Engine produces a result, THE Prediction_Engine SHALL return a binary classification label ("Liver Disease Detected" or "No Liver Disease Detected") and a probability score between 0.0 and 1.0.
5. WHEN a prediction is generated, THE Prediction_Engine SHALL persist the Prediction_Result, the algorithm used, the probability score, and a timestamp to the Database.
6. WHEN a prediction request is received, THE Prediction_Engine SHALL return a Prediction_Result within 5 seconds under normal operating conditions.

---

### Requirement 5: Model Training and Evaluation

**User Story:** As a machine learning engineer, I want each model to be trained and evaluated against standard metrics, so that I can compare algorithm performance and select the most accurate model for deployment.

#### Acceptance Criteria

1. THE Model_Evaluator SHALL compute accuracy, precision, recall, F1-score, and confusion matrix (True Positive, True Negative, False Positive, False Negative counts) for each trained algorithm.
2. WHEN model training is complete, THE Model_Evaluator SHALL store evaluation metrics for each algorithm in the Database with a training timestamp.
3. THE System SHALL split the Dataset into a training set (80%) and a test set (20%) using stratified sampling to preserve class distribution.
4. THE Model_Evaluator SHALL apply k-fold cross-validation with k=5 during training to reduce overfitting.
5. WHEN a newly trained model achieves a higher accuracy than the currently deployed model on the test set, THE System SHALL replace the deployed model with the newly trained model and log the replacement event to the Database.
6. THE System SHALL retain evaluation metrics for all previously trained model versions in the Database for audit purposes.

---

### Requirement 6: Prediction Report Generation

**User Story:** As a healthcare professional, I want to download a structured prediction report for each patient, so that I can include the result in the patient's medical record and share it with other clinicians.

#### Acceptance Criteria

1. WHEN a Prediction_Result is generated, THE Report_Generator SHALL produce a report containing: patient demographic data, submitted medical parameter values, the selected algorithm, the prediction label, the probability score, and the report generation timestamp.
2. THE Report_Generator SHALL make the report available for download in PDF format.
3. WHEN a User requests a previously generated report, THE System SHALL retrieve the report from the Database and present it for download within 3 seconds.
4. THE Report_Generator SHALL assign a unique report identifier to each generated report and store the identifier in the Database.
5. IF report generation fails due to a system error, THEN THE System SHALL display an error message to the User and log the failure event with an error code to the Database.

---

### Requirement 7: User Authentication and Authorization

**User Story:** As an Admin, I want only authenticated users to access the prediction system, so that patient data is protected from unauthorized access.

#### Acceptance Criteria

1. WHEN a User attempts to access any system page, THE System SHALL redirect unauthenticated requests to the login page.
2. WHEN a User submits valid credentials, THE System SHALL create an authenticated session and redirect the User to the dashboard.
3. IF a User submits invalid credentials, THEN THE System SHALL display an authentication error message and increment a failed-login counter for that account.
4. WHEN a User account accumulates 5 consecutive failed login attempts, THE System SHALL lock the account and notify the Admin.
5. THE System SHALL enforce role-based access control, granting Admin users access to user management and model logs, and granting standard Users access to patient data entry, prediction, and report download only.
6. WHEN a User session remains inactive for 30 minutes, THE System SHALL invalidate the session and require re-authentication.

---

### Requirement 8: Dashboard and Results Visualization

**User Story:** As a healthcare professional, I want to view prediction results and summary statistics on a dashboard, so that I can monitor patient outcomes and system usage at a glance.

#### Acceptance Criteria

1. THE System SHALL display a dashboard presenting: total predictions made, count of positive predictions (liver disease detected), count of negative predictions, and a breakdown by algorithm used.
2. WHEN a prediction is completed, THE System SHALL display the Prediction_Result and probability score on the results page before offering the report download option.
3. THE System SHALL render a confusion matrix visualization for the currently deployed model on the Admin dashboard.
4. THE System SHALL display per-algorithm accuracy, precision, recall, and F1-score metrics on the Admin dashboard.
5. WHEN the Dashboard data is requested, THE System SHALL load and render the dashboard within 3 seconds.

---

### Requirement 9: Data Storage and Persistence

**User Story:** As a system administrator, I want all patient records, predictions, and model logs to be stored persistently, so that historical data is available for audit, retraining, and reporting.

#### Acceptance Criteria

1. THE Database SHALL store patient records in a `patients` table containing: patient ID, age, gender, and all submitted medical parameter values.
2. THE Database SHALL store prediction results in a `prediction_results` table containing: prediction ID, patient ID (foreign key), algorithm used, prediction label, probability score, and timestamp.
3. THE Database SHALL store user accounts in a `users` table containing: user ID, username, hashed password, role, and account status.
4. THE Database SHALL store generated reports in a `reports` table containing: report ID, prediction ID (foreign key), file path, and generation timestamp.
5. THE Database SHALL store model training logs in a `model_logs` table containing: log ID, algorithm name, accuracy, precision, recall, F1-score, training timestamp, and deployment status.
6. THE System SHALL use parameterized queries for all Database interactions to prevent SQL injection.

---

### Requirement 10: System Availability and Error Handling

**User Story:** As a healthcare professional, I want the system to handle errors gracefully and remain available during normal operation, so that clinical workflows are not disrupted.

#### Acceptance Criteria

1. WHEN an unhandled server-side error occurs, THE System SHALL return a user-facing error page with a reference code and log the full error details to the application log, without exposing stack traces to the User.
2. WHEN the Database is unreachable, THE System SHALL display a service-unavailable message to the User and log the connectivity failure with a timestamp.
3. THE System SHALL respond to all web requests with an HTTP response within 10 seconds under normal load conditions.
4. IF the ML_Model file is missing or corrupted at startup, THEN THE System SHALL log a critical error and prevent the application from starting until the model file is restored.
5. THE System SHALL log all prediction requests, authentication events, and system errors to a persistent application log with ISO 8601 timestamps.
