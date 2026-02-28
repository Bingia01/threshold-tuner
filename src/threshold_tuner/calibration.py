"""
CalibratedScorer — standalone probability calibration.

Why not just use sklearn's CalibratedClassifierCV?
Because that wraps the *entire estimator* and requires re-fitting it.
Here, you may already have probabilities from any source (a deployed model,
a Kaggle submission, an ensemble average) and just want to calibrate them.

This uses isotonic regression: a non-parametric method that fits a monotonic
step function mapping raw probabilities to calibrated ones. It's more
flexible than Platt scaling (logistic regression) and doesn't assume any
particular shape for the calibration curve.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from threshold_tuner._validation import (
    validate_binary_labels,
    validate_probabilities,
    validate_same_length,
)


class CalibratedScorer:
    """Calibrate predicted probabilities using isotonic regression.

    Calibration means adjusting probabilities so they reflect true
    frequencies. For example, among all samples you predict as "70%
    likely positive," roughly 70% should actually be positive.

    Usage
    -----
        calibrator = CalibratedScorer()
        calibrator.fit(y_val, raw_proba_val)
        calibrated_proba = calibrator.transform(raw_proba_test)

    Parameters
    ----------
    clip : bool, optional
        Whether to clip calibrated probabilities to [0, 1]. Default True.
        Isotonic regression can sometimes produce values slightly outside
        this range due to floating-point arithmetic.
    """

    def __init__(self, clip: bool = True) -> None:
        self._clip = clip
        self._iso: IsotonicRegression | None = None

    def fit(
        self,
        y_true: NDArray,
        y_proba: NDArray,  # type: ignore[type-arg]
    ) -> CalibratedScorer:
        """Fit the isotonic regression calibrator.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            True binary labels (0 or 1).
        y_proba : array-like of shape (n_samples,)
            Raw predicted probabilities.

        Returns
        -------
        self
        """
        y_true_arr = validate_binary_labels(y_true)
        y_proba_arr = validate_probabilities(y_proba)
        validate_same_length(y_true_arr, y_proba_arr)

        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(y_proba_arr, y_true_arr.astype(float))

        return self

    def transform(self, y_proba: NDArray) -> NDArray[np.floating]:  # type: ignore[type-arg]
        """Calibrate raw probabilities.

        Parameters
        ----------
        y_proba : array-like of shape (n_samples,)
            Raw predicted probabilities to calibrate.

        Returns
        -------
        np.ndarray
            Calibrated probabilities.

        Raises
        ------
        RuntimeError
            If fit() has not been called yet.
        """
        if self._iso is None:
            raise RuntimeError("Call fit() before transform().")

        y_proba_arr = validate_probabilities(y_proba)
        calibrated: NDArray[np.floating] = self._iso.predict(y_proba_arr)

        if self._clip:
            calibrated = np.clip(calibrated, 0.0, 1.0)

        return calibrated

    def fit_transform(
        self,
        y_true: NDArray,
        y_proba: NDArray,  # type: ignore[type-arg]
    ) -> NDArray[np.floating]:
        """Fit calibrator and transform in one step.

        Parameters
        ----------
        y_true : array-like
            True binary labels.
        y_proba : array-like
            Raw predicted probabilities.

        Returns
        -------
        np.ndarray
            Calibrated probabilities.
        """
        self.fit(y_true, y_proba)
        return self.transform(y_proba)
