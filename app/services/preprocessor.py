"""Preprocessing pipeline for liver disease patient data.

Wraps a scikit-learn ColumnTransformer that applies:
  - Median imputation + MinMaxScaler on all continuous numeric columns
  - Mode imputation + OrdinalEncoder (Female=0, Male=1) on the gender column

The same fitted pipeline artifact is used at both training time (fit_transform)
and inference time (transform), guaranteeing identical transformations and
eliminating training-serving skew.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

# Default artifact location — relative to this file's package root.
_DEFAULT_PIPELINE_PATH = str(
    Path(__file__).resolve().parent.parent / "ml" / "artifacts" / "preprocessor_pipeline.joblib"
)


class Preprocessor:
    """Cleans, normalises, and encodes raw patient records.

    The preprocessing pipeline is a :class:`~sklearn.compose.ColumnTransformer`
    composed of two sub-pipelines:

    * **Numeric pipeline** — ``SimpleImputer(strategy='median')`` followed by
      ``MinMaxScaler``, applied to all continuous numeric columns.
    * **Categorical pipeline** — ``SimpleImputer(strategy='most_frequent')``
      followed by ``OrdinalEncoder(categories=[['Female', 'Male']])``, applied
      to the ``gender`` column (Female → 0, Male → 1).

    Usage during training::

        preprocessor = Preprocessor()
        X = preprocessor.fit_transform(train_df)

    Usage during inference::

        preprocessor = Preprocessor()
        x = preprocessor.transform(patient_dict)

    Args:
        pipeline_path: Path to the serialised :class:`~sklearn.compose.ColumnTransformer`
            artifact.  Defaults to ``app/ml/artifacts/preprocessor_pipeline.joblib``.
            If the file does not exist at construction time the pipeline is set
            to ``None`` and will be loaded lazily on the first call to
            :meth:`transform`.
    """

    # ------------------------------------------------------------------
    # Class-level column definitions
    # ------------------------------------------------------------------

    NUMERIC_COLUMNS: list[str] = [
        "age",
        "total_bilirubin",
        "direct_bilirubin",
        "alkaline_phosphotase",
        "alamine_aminotransferase",
        "aspartate_aminotransferase",
        "total_proteins",
        "albumin",
        "albumin_globulin_ratio",
    ]

    CATEGORICAL_COLUMNS: list[str] = ["gender"]

    def __init__(self, pipeline_path: str = _DEFAULT_PIPELINE_PATH) -> None:
        self._pipeline_path = pipeline_path
        self._pipeline: Optional[ColumnTransformer] = None

        # Attempt to load an existing artifact; silently defer if absent.
        if os.path.exists(pipeline_path):
            self._pipeline = joblib.load(pipeline_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> ColumnTransformer:
        """Construct a fresh, unfitted :class:`~sklearn.compose.ColumnTransformer`."""
        numeric_pipeline = Pipeline(
            steps=[
                # np.nan is the default missing_values sentinel; pandas already
                # converts None → NaN for numeric (float/int) columns.
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                # After _prepare_dataframe() normalises None → np.nan in the
                # gender column, the default missing_values=np.nan works here.
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[["Female", "Male"]],
                        handle_unknown="use_encoded_value",
                        unknown_value=np.nan,
                    ),
                ),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, self.NUMERIC_COLUMNS),
                ("categorical", categorical_pipeline, self.CATEGORICAL_COLUMNS),
            ],
            remainder="drop",
        )

    @staticmethod
    def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Normalise missing values so the sklearn pipeline handles them uniformly.

        * Numeric columns: pandas already converts ``None`` → ``np.nan`` for
          float columns; integer columns with ``None`` are upcast to float.
        * Categorical columns: both ``None`` and ``np.nan`` are converted to
          ``np.nan`` so that ``SimpleImputer(missing_values=np.nan)`` can
          detect and impute them.

        Args:
            df: Input DataFrame (not modified in place).

        Returns:
            A copy of *df* with normalised missing values.
        """
        df = df.copy()
        for col in Preprocessor.CATEGORICAL_COLUMNS:
            if col in df.columns:
                # Replace Python None and any float NaN with np.nan uniformly.
                # pd.isna() returns True for both None and np.nan.
                df[col] = df[col].where(~df[col].isna(), other=np.nan)
        return df

    def _load_pipeline(self) -> ColumnTransformer:
        """Return the loaded pipeline, raising if the artifact is missing."""
        if self._pipeline is not None:
            return self._pipeline

        if not os.path.exists(self._pipeline_path):
            raise FileNotFoundError(
                f"Preprocessor pipeline artifact not found at '{self._pipeline_path}'. "
                "Run fit_transform() on training data first to create the artifact."
            )

        self._pipeline = joblib.load(self._pipeline_path)
        return self._pipeline

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame, skip_dedup: bool = False) -> np.ndarray:
        """Fit the preprocessing pipeline on *df* and return the transformed array.

        This method is intended for use during model training only.  It:

        1. Drops duplicate rows from *df* (Requirement 2.3) unless *skip_dedup*
           is ``True`` (use when the caller has already deduplicated the full
           dataset including the target column, to keep X and y aligned).
        2. Builds a fresh :class:`~sklearn.compose.ColumnTransformer`.
        3. Fits the transformer on *df* and transforms it.
        4. Persists the fitted transformer to ``pipeline_path`` via
           :func:`joblib.dump` so that identical transformations can be
           applied at inference time.

        Args:
            df: A :class:`~pandas.DataFrame` containing at least the columns
                listed in :attr:`NUMERIC_COLUMNS` and :attr:`CATEGORICAL_COLUMNS`.
                The target column (if present) should be excluded before calling
                this method.
            skip_dedup: If ``True``, skip the internal ``drop_duplicates()`` call.
                Use this when the caller has already deduplicated the full dataset
                (features + target) to ensure X and y stay aligned.

        Returns:
            A 2-D :class:`~numpy.ndarray` of shape ``(n_samples, n_features)``
            with no NaN values, where numeric features are scaled to [0, 1] and
            gender is encoded as 0 (Female) or 1 (Male).
        """
        # Requirement 2.3 — remove duplicate records before training.
        if not skip_dedup:
            df = df.drop_duplicates().reset_index(drop=True)

        # Normalise None / NaN so the sklearn imputers handle them uniformly.
        df = self._prepare_dataframe(df)

        pipeline = self._build_pipeline()
        transformed = pipeline.fit_transform(df)

        # Persist the fitted pipeline so inference uses identical transforms.
        os.makedirs(os.path.dirname(self._pipeline_path), exist_ok=True)
        joblib.dump(pipeline, self._pipeline_path)
        self._pipeline = pipeline

        return transformed

    def transform(self, raw_record: dict) -> np.ndarray:
        """Apply the fitted pipeline to a single patient record.

        Args:
            raw_record: A dict mapping field names to values.  All keys in
                :attr:`NUMERIC_COLUMNS` and :attr:`CATEGORICAL_COLUMNS` should
                be present; missing values are imputed by the pipeline using
                the statistics computed during training.

        Returns:
            A 1-D :class:`~numpy.ndarray` with no NaN values.  Numeric features
            are scaled to [0, 1] and gender is encoded as 0 (Female) or 1 (Male).

        Raises:
            FileNotFoundError: If the pipeline artifact has not been created yet.
        """
        pipeline = self._load_pipeline()

        # Wrap the single record in a DataFrame so the ColumnTransformer
        # receives the expected 2-D tabular input.
        df = pd.DataFrame([raw_record])

        # Normalise None / NaN so the sklearn imputers handle them uniformly.
        df = self._prepare_dataframe(df)

        transformed = pipeline.transform(df)

        # Flatten to a 1-D array for downstream consumers.
        return transformed.flatten()
