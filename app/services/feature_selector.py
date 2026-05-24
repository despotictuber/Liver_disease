"""Feature selection based on Random Forest cumulative feature importance.

During training, ``FeatureSelector.fit()`` computes a ranked list of feature
names whose cumulative importance meets or exceeds a configurable threshold
(default 0.95) and persists that list as a joblib artifact.

At inference time, ``FeatureSelector.select()`` loads the saved mask and
filters the preprocessed feature array to retain only the selected columns,
ensuring the model always receives the same feature set it was trained on.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

# Default artifact location — relative to this file's package root.
DEFAULT_MASK_PATH: str = str(
    Path(__file__).resolve().parent.parent / "ml" / "artifacts" / "feature_mask.joblib"
)


class FeatureSelector:
    """Selects the most predictive features using Random Forest importance scores.

    The selector operates in two phases:

    * **Training** — :meth:`fit` computes a cumulative-importance mask from a
      trained Random Forest model and persists it to disk.
    * **Inference** — :meth:`select` loads the saved mask and applies it to
      filter a preprocessed feature array.

    Args:
        mask_path: Path to the serialised feature mask artifact.  Defaults to
            ``app/ml/artifacts/feature_mask.joblib``.  If the file does not
            exist at construction time the mask is set to ``None`` and will be
            loaded lazily on the first call to :meth:`select`.
    """

    def __init__(self, mask_path: str = DEFAULT_MASK_PATH) -> None:
        self._mask_path = mask_path
        self._mask: Optional[list[str]] = None

        # Attempt to load an existing artifact; silently defer if absent.
        if os.path.exists(mask_path):
            self._mask = joblib.load(mask_path)

        # Attributes populated by fit() for inspection.
        self.feature_importances_: Optional[np.ndarray] = None
        self.selected_features_: Optional[list[str]] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_mask(self) -> list[str]:
        """Return the loaded mask, raising if the artifact is missing."""
        if self._mask is not None:
            return self._mask

        if not os.path.exists(self._mask_path):
            raise FileNotFoundError(
                f"Feature mask artifact not found at '{self._mask_path}'. "
                "Run fit() on a trained Random Forest model first to create the artifact."
            )

        self._mask = joblib.load(self._mask_path)
        return self._mask

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        rf_model,
        feature_names: list[str],
        threshold: float = 0.95,
    ) -> list[str]:
        """Compute and save the cumulative importance feature mask.

        This method is intended for use during model training only.  It:

        1. Retrieves ``rf_model.feature_importances_``.
        2. Sorts features by importance in descending order.
        3. Computes the cumulative importance.
        4. Retains features until the cumulative importance reaches or exceeds
           *threshold*.
        5. Persists the list of selected feature names to ``mask_path`` via
           :func:`joblib.dump`.

        Args:
            rf_model: A fitted scikit-learn ``RandomForestClassifier`` (or any
                estimator that exposes a ``feature_importances_`` attribute).
            feature_names: Ordered list of feature names corresponding to the
                columns of the array the model was trained on.  The order must
                match the column order produced by the ``Preprocessor``'s
                ``ColumnTransformer`` (9 numeric columns followed by gender).
            threshold: Minimum cumulative importance to retain.  Defaults to
                0.95 (95 %).

        Returns:
            The list of selected feature names (also stored as
            :attr:`selected_features_`).
        """
        importances: np.ndarray = rf_model.feature_importances_

        # Sort indices by importance descending.
        sorted_indices = np.argsort(importances)[::-1]
        sorted_importances = importances[sorted_indices]

        # Compute cumulative importance.
        cumulative = np.cumsum(sorted_importances)

        # Retain features until cumulative importance >= threshold.
        # np.searchsorted finds the first index where cumulative >= threshold;
        # we add 1 to include that feature in the selection.
        cutoff = int(np.searchsorted(cumulative, threshold)) + 1
        # Clamp to the total number of features.
        cutoff = min(cutoff, len(feature_names))

        selected_indices = sorted_indices[:cutoff]
        selected_features: list[str] = [feature_names[i] for i in selected_indices]

        # Store for external inspection.
        self.feature_importances_ = importances
        self.selected_features_ = selected_features

        # Persist the mask.
        self._mask = selected_features
        os.makedirs(os.path.dirname(self._mask_path), exist_ok=True)
        joblib.dump(selected_features, self._mask_path)

        return selected_features

    def select(self, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
        """Apply the stored mask to retain only selected features.

        Supports both 2-D arrays (batch of samples) and 1-D arrays (single
        sample flattened).

        Args:
            X: Feature array of shape ``(n_samples, n_features)`` or
               ``(n_features,)`` produced by the ``Preprocessor``.
            feature_names: Ordered list of feature names corresponding to the
                columns of *X*.

        Returns:
            A filtered array containing only the columns whose names appear in
            the saved mask.  Shape is ``(n_samples, n_selected)`` for 2-D
            input or ``(n_selected,)`` for 1-D input.

        Raises:
            FileNotFoundError: If the mask artifact has not been created yet.
        """
        mask = self._load_mask()

        # Build an ordered list of column indices to keep.
        # Preserve the order defined by the mask (importance-ranked).
        indices: list[int] = []
        for name in mask:
            if name in feature_names:
                indices.append(feature_names.index(name))

        indices_arr = np.array(indices, dtype=int)

        if X.ndim == 1:
            return X[indices_arr]
        else:
            return X[:, indices_arr]
