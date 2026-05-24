"""Model training pipeline for the Liver Disease Prediction System.

Trains all four classifiers (Logistic Regression, Decision Tree, Random Forest,
SVM) on the ILPD dataset, evaluates each on a held-out test set, persists the
fitted pipelines as ``.joblib`` artifacts, and optionally stores metrics in the
``model_logs`` table via :class:`~app.services.repositories.ModelLogRepository`.

Implements Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 3.3
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from app.ml.evaluator import EvaluationMetrics, ModelEvaluator
from app.models.model_log import ModelLog
from app.services.feature_selector import FeatureSelector
from app.services.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Artifact directory (relative to this file's package root)
# ---------------------------------------------------------------------------

_ARTIFACTS_DIR = str(
    Path(__file__).resolve().parent / "artifacts"
)

# ---------------------------------------------------------------------------
# Column name mapping: CSV → system field names
#
# Supports two common formats:
#   1. Standard ILPD (UCI/Kaggle) column names
#   2. LPD dataset column names (with \xa0 non-breaking space prefixes)
# ---------------------------------------------------------------------------

_COLUMN_RENAME: dict[str, str] = {
    # Standard ILPD format
    "Age": "age",
    "Gender": "gender",
    "Total_Bilirubin": "total_bilirubin",
    "Direct_Bilirubin": "direct_bilirubin",
    "Alkaline_Phosphotase": "alkaline_phosphotase",
    "Alamine_Aminotransferase": "alamine_aminotransferase",
    "Aspartate_Aminotransferase": "aspartate_aminotransferase",
    "Total_Protiens": "total_proteins",
    "Albumin": "albumin",
    "Albumin_and_Globulin_Ratio": "albumin_globulin_ratio",
    "Dataset": "dataset",
    # LPD dataset format
    "Age of the patient": "age",
    "Gender of the patient": "gender",
    "Total Bilirubin": "total_bilirubin",
    "Direct Bilirubin": "direct_bilirubin",
    "Alkphos Alkaline Phosphotase": "alkaline_phosphotase",
    "Sgpt Alamine Aminotransferase": "alamine_aminotransferase",
    "Sgot Aspartate Aminotransferase": "aspartate_aminotransferase",
    "Total Protiens": "total_proteins",
    "ALB Albumin": "albumin",
    "A/G Ratio Albumin and Globulin Ratio": "albumin_globulin_ratio",
    "Result": "dataset",
}

# Target column name after renaming
_TARGET_COLUMN = "dataset"

# Feature names produced by the Preprocessor's ColumnTransformer:
# 9 numeric columns (in NUMERIC_COLUMNS order) + 1 categorical (gender)
_FEATURE_NAMES: list[str] = Preprocessor.NUMERIC_COLUMNS + Preprocessor.CATEGORICAL_COLUMNS

# ---------------------------------------------------------------------------
# Algorithm definitions
# ---------------------------------------------------------------------------

_ALGORITHMS: dict[str, Any] = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "svm": SVC(probability=True, random_state=42),
}

# Artifact file names per algorithm
_ARTIFACT_NAMES: dict[str, str] = {
    "logistic_regression": "logistic_regression_pipeline.joblib",
    "decision_tree": "decision_tree_pipeline.joblib",
    "random_forest": "random_forest_pipeline.joblib",
    "svm": "svm_pipeline.joblib",
}


# ---------------------------------------------------------------------------
# TrainedModel dataclass
# ---------------------------------------------------------------------------


@dataclass
class TrainedModel:
    """Holds a trained estimator together with its evaluation results.

    Attributes:
        algorithm: Short algorithm identifier (e.g. ``"random_forest"``).
        model: The fitted scikit-learn estimator (a :class:`~sklearn.pipeline.Pipeline`).
        metrics: Evaluation metrics computed on the held-out test set.
        cv_score: Mean 5-fold cross-validation accuracy on the training set.
        artifact_path: Absolute path to the persisted ``.joblib`` file.
    """

    algorithm: str
    model: Any  # fitted sklearn estimator / Pipeline
    metrics: EvaluationMetrics
    cv_score: float
    artifact_path: str


# ---------------------------------------------------------------------------
# ModelTrainer
# ---------------------------------------------------------------------------


class ModelTrainer:
    """Trains all four classifiers and persists the resulting artifacts.

    Usage::

        trainer = ModelTrainer()
        results = trainer.train_all("path/to/indian_liver_patient.csv")

    Args:
        artifacts_dir: Directory where ``.joblib`` files are written.
            Defaults to ``app/ml/artifacts/``.
        preprocessor_path: Path for the preprocessor pipeline artifact.
            Defaults to the standard location used by :class:`~app.services.preprocessor.Preprocessor`.
        mask_path: Path for the feature mask artifact.
            Defaults to the standard location used by :class:`~app.services.feature_selector.FeatureSelector`.
    """

    def __init__(
        self,
        artifacts_dir: str = _ARTIFACTS_DIR,
        preprocessor_path: Optional[str] = None,
        mask_path: Optional[str] = None,
    ) -> None:
        self._artifacts_dir = artifacts_dir
        os.makedirs(self._artifacts_dir, exist_ok=True)

        # Build Preprocessor and FeatureSelector with optional custom paths
        preprocessor_kwargs: dict[str, Any] = {}
        if preprocessor_path is not None:
            preprocessor_kwargs["pipeline_path"] = preprocessor_path

        selector_kwargs: dict[str, Any] = {}
        if mask_path is not None:
            selector_kwargs["mask_path"] = mask_path

        self._preprocessor = Preprocessor(**preprocessor_kwargs)
        self._feature_selector = FeatureSelector(**selector_kwargs)
        self._evaluator = ModelEvaluator()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_dataset(self, dataset_path: str) -> pd.DataFrame:
        """Load the ILPD CSV, rename columns, and drop duplicates.

        Args:
            dataset_path: Path to the CSV file.

        Returns:
            A cleaned :class:`~pandas.DataFrame` with system field names.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
            ValueError: If required columns are missing after renaming.
        """
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"Dataset CSV not found at '{dataset_path}'."
            )

        # Try UTF-8 first; fall back to latin-1 for datasets with non-ASCII bytes
        try:
            df = pd.read_csv(dataset_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(dataset_path, encoding="latin-1")

        # Strip leading/trailing whitespace and non-breaking spaces (\xa0)
        # from column names — some LPD exports prefix columns with \xa0
        df.columns = [c.strip().lstrip("\xa0").strip() for c in df.columns]

        # Rename only the columns that are present in the CSV
        rename_map = {k: v for k, v in _COLUMN_RENAME.items() if k in df.columns}
        df = df.rename(columns=rename_map)

        # Drop duplicates (Requirement 2.3 / 5.3)
        df = df.drop_duplicates().reset_index(drop=True)

        # Validate required columns
        required = set(_FEATURE_NAMES) | {_TARGET_COLUMN}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Dataset is missing required columns after renaming: {missing}"
            )

        return df

    def _build_pipeline(self, estimator: Any) -> Pipeline:
        """Wrap an estimator in a single-step sklearn Pipeline.

        Preprocessing is handled separately by :class:`~app.services.preprocessor.Preprocessor`,
        so the pipeline contains only the classifier step.

        Args:
            estimator: An unfitted scikit-learn estimator.

        Returns:
            A :class:`~sklearn.pipeline.Pipeline` with a single ``"classifier"`` step.
        """
        return Pipeline(steps=[("classifier", estimator)])

    def _artifact_path(self, algorithm: str) -> str:
        """Return the full path for an algorithm's ``.joblib`` artifact."""
        return os.path.join(self._artifacts_dir, _ARTIFACT_NAMES[algorithm])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_all(
        self,
        dataset_path: str,
        model_log_repo=None,
    ) -> dict[str, TrainedModel]:
        """Train all four classifiers, evaluate, persist artifacts, and log metrics.

        Training procedure (Requirements 5.1–5.6, 3.3):

        1. Load dataset CSV and drop duplicates.
        2. Run :meth:`~app.services.preprocessor.Preprocessor.fit_transform` to
           impute, encode, and scale features.
        3. Stratified 80/20 train/test split (Requirement 5.3).
        4. For each algorithm:
           a. 5-fold cross-validation on the training set (Requirement 5.4).
           b. Fit the pipeline on the full training set.
           c. Evaluate on the held-out test set (Requirement 5.1).
           d. Persist the fitted pipeline as a ``.joblib`` file (Requirement 5.2).
           e. Store metrics in ``model_logs`` via *model_log_repo* (Requirement 5.2).
        5. Compute the feature importance mask from the Random Forest model and
           persist it (Requirement 3.3).
        6. Mark the highest-accuracy model as ``deployed=True`` (Requirement 5.5).

        Args:
            dataset_path: Path to the ILPD CSV file.
            model_log_repo: An optional
                :class:`~app.services.repositories.ModelLogRepository` instance.
                When provided, evaluation metrics for each algorithm are saved to
                the ``model_logs`` table and the best model is marked as deployed.
                When ``None``, DB saving is skipped (useful for testing without a
                Flask application context).

        Returns:
            A dict mapping algorithm name (e.g. ``"random_forest"``) to a
            :class:`TrainedModel` instance containing the fitted model, metrics,
            CV score, and artifact path.
        """
        logger.info("Starting training pipeline. Dataset: %s", dataset_path)

        # ------------------------------------------------------------------
        # Step 1: Load and clean dataset
        # ------------------------------------------------------------------
        df = self._load_dataset(dataset_path)
        logger.info("Loaded dataset: %d rows after deduplication.", len(df))

        # Separate features and target — both derived from the same deduplicated
        # DataFrame so their row counts are guaranteed to match.
        X_df = df[_FEATURE_NAMES].copy()
        y = df[_TARGET_COLUMN].values  # 1 = liver disease, 2 = no liver disease

        # ------------------------------------------------------------------
        # Step 2: Preprocess (impute, encode, scale) — fits the pipeline.
        # Pass skip_dedup=True because _load_dataset already deduplicated the
        # full dataset (features + target), keeping X and y aligned.
        # ------------------------------------------------------------------
        X = self._preprocessor.fit_transform(X_df, skip_dedup=True)
        logger.info("Preprocessing complete. Feature matrix shape: %s", X.shape)

        # ------------------------------------------------------------------
        # Step 3: Stratified 80/20 train/test split (Requirement 5.3)
        # ------------------------------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        logger.info(
            "Train/test split: %d train samples, %d test samples.",
            len(X_train),
            len(X_test),
        )

        # ------------------------------------------------------------------
        # Step 4: Train, cross-validate, evaluate, and persist each algorithm
        # ------------------------------------------------------------------
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results: dict[str, TrainedModel] = {}
        saved_logs: dict[str, ModelLog] = {}

        for algo_name, estimator in _ALGORITHMS.items():
            logger.info("Training algorithm: %s", algo_name)

            pipeline = self._build_pipeline(estimator)

            # 5-fold cross-validation on training set (Requirement 5.4)
            cv_scores = cross_val_score(
                pipeline, X_train, y_train, cv=cv, scoring="accuracy"
            )
            cv_mean = float(np.mean(cv_scores))
            logger.info(
                "%s — CV accuracy: %.4f ± %.4f",
                algo_name,
                cv_mean,
                float(np.std(cv_scores)),
            )

            # Fit on full training set
            pipeline.fit(X_train, y_train)

            # Evaluate on held-out test set (Requirement 5.1)
            metrics = self._evaluator.evaluate(pipeline, X_test, y_test)
            logger.info(
                "%s — Test accuracy: %.4f, F1: %.4f",
                algo_name,
                metrics.accuracy,
                metrics.f1_score,
            )

            # Persist the fitted pipeline (Requirement 5.2)
            artifact_path = self._artifact_path(algo_name)
            joblib.dump(pipeline, artifact_path)
            logger.info("%s — Artifact saved to: %s", algo_name, artifact_path)

            results[algo_name] = TrainedModel(
                algorithm=algo_name,
                model=pipeline,
                metrics=metrics,
                cv_score=cv_mean,
                artifact_path=artifact_path,
            )

            # Persist metrics to DB if a repo was provided (Requirement 5.2, 5.6)
            if model_log_repo is not None:
                # Feature set will be updated after FeatureSelector.fit() below;
                # for now store a placeholder — we update the RF log after step 5.
                # For non-RF algorithms, the feature set is the full feature list.
                feature_set_json = json.dumps(_FEATURE_NAMES)

                log = ModelLog(
                    algorithm=algo_name,
                    accuracy=metrics.accuracy,
                    precision_score=metrics.precision,
                    recall=metrics.recall,
                    f1_score=metrics.f1_score,
                    tp=metrics.tp,
                    tn=metrics.tn,
                    fp=metrics.fp,
                    fn=metrics.fn,
                    feature_set=feature_set_json,
                    deployed=False,
                )
                saved_log = model_log_repo.save(log)
                saved_logs[algo_name] = saved_log
                logger.info(
                    "%s — Metrics saved to model_logs (id=%s).",
                    algo_name,
                    saved_log.id,
                )

        # ------------------------------------------------------------------
        # Step 5: Compute feature importance mask from Random Forest
        #         (Requirement 3.3)
        # ------------------------------------------------------------------
        rf_pipeline = results["random_forest"].model
        # The pipeline has a single "classifier" step
        rf_estimator = rf_pipeline.named_steps["classifier"]

        selected_features = self._feature_selector.fit(
            rf_estimator, _FEATURE_NAMES, threshold=0.95
        )
        logger.info(
            "Feature selection complete. Selected %d / %d features: %s",
            len(selected_features),
            len(_FEATURE_NAMES),
            selected_features,
        )

        # Update the feature_set on all saved DB logs to reflect the selected
        # features (Requirement 3.3 — log the feature set with timestamp)
        if model_log_repo is not None:
            selected_json = json.dumps(selected_features)
            for algo_name, saved_log in saved_logs.items():
                saved_log.feature_set = selected_json
                model_log_repo.save(saved_log)
            logger.info("Updated feature_set in model_logs for all algorithms.")

        # ------------------------------------------------------------------
        # Step 6: Mark the highest-accuracy model as deployed (Requirement 5.5)
        # ------------------------------------------------------------------
        best_algo = max(
            results, key=lambda name: results[name].metrics.accuracy
        )
        logger.info(
            "Best algorithm: %s (accuracy=%.4f). Marking as deployed.",
            best_algo,
            results[best_algo].metrics.accuracy,
        )

        if model_log_repo is not None and best_algo in saved_logs:
            best_log = saved_logs[best_algo]
            best_log.deployed = True
            model_log_repo.save(best_log)
            logger.info(
                "Model log id=%s marked as deployed.", best_log.id
            )

        logger.info("Training pipeline complete.")
        return results
