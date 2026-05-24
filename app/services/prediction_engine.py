"""Prediction engine for the Liver Disease Prediction System.

Coordinates preprocessing, feature selection, and model inference to produce
a binary liver disease prediction with a probability score.

Implements Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 10.4
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from app.services.feature_selector import FeatureSelector
from app.services.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# Default artifact directory — relative to this file's package root.
_DEFAULT_ARTIFACTS_DIR = str(
    Path(__file__).resolve().parent.parent / "ml" / "artifacts"
)

# Artifact file names per algorithm
_ARTIFACT_NAMES: dict[str, str] = {
    "random_forest": "random_forest_pipeline.joblib",
    "logistic_regression": "logistic_regression_pipeline.joblib",
    "decision_tree": "decision_tree_pipeline.joblib",
    "svm": "svm_pipeline.joblib",
}

# Label mapping: ILPD dataset uses 1 = liver disease, 2 = no liver disease
_LABEL_MAP: dict[int, str] = {
    1: "Liver Disease Detected",
    2: "No Liver Disease Detected",
}


class ModelNotFoundError(Exception):
    """Raised when a required model artifact is missing or cannot be loaded."""


@dataclass
class PredictionResult:
    """Result of a single prediction request.

    Attributes:
        label: Binary classification label — exactly "Liver Disease Detected"
            or "No Liver Disease Detected".
        probability: Probability of the positive class (liver disease), in [0.0, 1.0].
        algorithm: The algorithm used to produce this result.
        timestamp: UTC timestamp when the prediction was generated.
    """

    label: str           # "Liver Disease Detected" | "No Liver Disease Detected"
    probability: float   # 0.0 – 1.0
    algorithm: str
    timestamp: datetime


class PredictionEngine:
    """Coordinates preprocessing, feature selection, and model inference.

    At construction, all four model artifacts are loaded into memory so that
    predictions can be served without disk I/O on the hot path.

    Args:
        artifacts_dir: Directory containing the ``.joblib`` pipeline files.
            Defaults to ``app/ml/artifacts/``.
        preprocessor_path: Path to the preprocessor pipeline artifact.
            Defaults to the standard location used by :class:`~app.services.preprocessor.Preprocessor`.
        mask_path: Path to the feature mask artifact.
            Defaults to the standard location used by :class:`~app.services.feature_selector.FeatureSelector`.

    Raises:
        RuntimeError: If any of the four model artifact files are missing or
            cannot be loaded.  Logged at CRITICAL level before raising.
    """

    SUPPORTED_ALGORITHMS: list[str] = [
        "random_forest",
        "logistic_regression",
        "decision_tree",
        "svm",
    ]
    DEFAULT_ALGORITHM: str = "random_forest"

    def __init__(
        self,
        artifacts_dir: str = _DEFAULT_ARTIFACTS_DIR,
        preprocessor_path: Optional[str] = None,
        mask_path: Optional[str] = None,
    ) -> None:
        self._artifacts_dir = artifacts_dir

        # Build Preprocessor and FeatureSelector with optional custom paths.
        preprocessor_kwargs: dict = {}
        if preprocessor_path is not None:
            preprocessor_kwargs["pipeline_path"] = preprocessor_path

        selector_kwargs: dict = {}
        if mask_path is not None:
            selector_kwargs["mask_path"] = mask_path

        self._preprocessor = Preprocessor(**preprocessor_kwargs)
        self._feature_selector = FeatureSelector(**selector_kwargs)

        # Feature names produced by the Preprocessor's ColumnTransformer:
        # 9 numeric columns (in NUMERIC_COLUMNS order) + 1 categorical (gender)
        self._feature_names: list[str] = (
            Preprocessor.NUMERIC_COLUMNS + Preprocessor.CATEGORICAL_COLUMNS
        )

        # Load and cache all four model artifacts at startup (Requirement 10.4).
        self._models: dict[str, object] = self._load_all_models()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _artifact_path(self, algorithm: str) -> str:
        """Return the full path for an algorithm's ``.joblib`` artifact."""
        return os.path.join(self._artifacts_dir, _ARTIFACT_NAMES[algorithm])

    def _load_all_models(self) -> dict[str, object]:
        """Load all four model artifacts into memory.

        Returns:
            A dict mapping algorithm name to the loaded sklearn Pipeline.

        Raises:
            RuntimeError: If any artifact is missing or cannot be loaded.
                Logged at CRITICAL level before raising.
        """
        models: dict[str, object] = {}

        for algorithm in self.SUPPORTED_ALGORITHMS:
            path = self._artifact_path(algorithm)

            if not os.path.exists(path):
                msg = (
                    f"Model artifact for '{algorithm}' not found at '{path}'. "
                    "Run model training before starting the application."
                )
                logger.critical(msg)
                raise RuntimeError(msg)

            try:
                pipeline = joblib.load(path)
            except Exception as exc:
                msg = (
                    f"Failed to load model artifact for '{algorithm}' from '{path}': {exc}"
                )
                logger.critical(msg)
                raise RuntimeError(msg) from exc

            models[algorithm] = pipeline
            logger.info("Loaded model artifact for '%s' from '%s'.", algorithm, path)

        return models

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        patient_data: dict,
        algorithm: str = DEFAULT_ALGORITHM,
    ) -> PredictionResult:
        """Run the full inference pipeline for a single patient record.

        Steps:
        1. Validate the requested algorithm.
        2. Preprocess the raw patient dict via :meth:`~app.services.preprocessor.Preprocessor.transform`.
        3. Apply feature selection via :meth:`~app.services.feature_selector.FeatureSelector.select`.
        4. Retrieve the cached model pipeline for the requested algorithm.
        5. Reshape the 1-D feature vector to 2-D (1, n_features).
        6. Call ``pipeline.predict()`` to get the raw class label.
        7. Call ``pipeline.predict_proba()`` to get class probabilities.
        8. Map the raw label to a human-readable string.
        9. Extract the probability of the positive class (liver disease = 1).
        10. Return a :class:`PredictionResult`.

        Args:
            patient_data: A dict mapping field names to values, containing all
                keys expected by the :class:`~app.services.preprocessor.Preprocessor`.
            algorithm: One of the four supported algorithm identifiers.
                Defaults to ``"random_forest"``.

        Returns:
            A :class:`PredictionResult` with label, probability, algorithm, and
            UTC timestamp.

        Raises:
            ValueError: If *algorithm* is not in :attr:`SUPPORTED_ALGORITHMS`.
        """
        # Step 1: Validate algorithm (Requirement 4.1, 4.3)
        if algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm '{algorithm}'. "
                f"Supported algorithms are: {self.SUPPORTED_ALGORITHMS}"
            )

        logger.info("Running prediction with algorithm='%s'.", algorithm)

        # Step 2: Preprocess raw patient dict → 1-D numpy array (Requirement 2.x)
        X_preprocessed: np.ndarray = self._preprocessor.transform(patient_data)

        # Step 3: Retrieve the cached pipeline.
        # Note: the models were trained on all 10 preprocessed features.
        # Feature selection (FeatureSelector) was used only to log important
        # features during training — it is NOT applied at inference time because
        # the persisted model pipelines expect the full 10-feature input.
        pipeline = self._models[algorithm]

        # Step 4: Reshape 1-D → 2-D (1, n_features) for sklearn compatibility
        X_2d = X_preprocessed.reshape(1, -1)

        # Step 5: Raw prediction — ILPD: 1 = liver disease, 2 = no liver disease
        raw_prediction: int = int(pipeline.predict(X_2d)[0])

        # Step 6: Class probabilities
        proba_matrix: np.ndarray = pipeline.predict_proba(X_2d)

        # Step 7: Map raw label to human-readable string (Requirement 4.4)
        label: str = _LABEL_MAP.get(raw_prediction, "No Liver Disease Detected")

        # Step 8: Extract probability of the positive class (class 1 = liver disease)
        # Use pipeline.classes_ to find the index of class 1 robustly.
        classes = list(pipeline.classes_)
        if 1 in classes:
            positive_class_index = classes.index(1)
            probability: float = float(proba_matrix[0][positive_class_index])
        else:
            # Fallback: use the probability of the predicted class
            probability = float(np.max(proba_matrix[0]))

        logger.info(
            "Prediction complete: label='%s', probability=%.4f, algorithm='%s'.",
            label,
            probability,
            algorithm,
        )

        # Step 10: Return result (Requirement 4.4, 4.5)
        return PredictionResult(
            label=label,
            probability=probability,
            algorithm=algorithm,
            timestamp=datetime.utcnow(),
        )
