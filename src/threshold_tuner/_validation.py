"""
Input validation helpers (internal).

Every public function in threshold-tuner calls these before doing
real work. This way, users get clear error messages instead of
cryptic numpy/sklearn exceptions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def validate_binary_labels(y_true: NDArray[np.intp]) -> NDArray[np.intp]:
    """Validate and coerce binary labels.

    Checks:
    1. Array is not empty
    2. Is 1-dimensional
    3. Contains only 0 and 1
    4. Contains both classes (not all-zeros or all-ones)

    Returns the validated array as a numpy int array.
    """
    y = np.asarray(y_true)

    if y.ndim != 1:
        raise ValueError(f"y_true must be 1-dimensional, got shape {y.shape}")

    if len(y) == 0:
        raise ValueError("y_true is empty — need at least one sample.")

    unique = set(np.unique(y))
    if not unique.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0 and 1, got unique values: {sorted(unique)}")

    if unique == {0}:
        raise ValueError("y_true contains only 0s — need at least one positive sample.")
    if unique == {1}:
        raise ValueError("y_true contains only 1s — need at least one negative sample.")

    return y


def validate_probabilities(y_proba: NDArray[np.floating]) -> NDArray[np.floating]:
    """Validate predicted probabilities.

    Checks:
    1. Array is not empty
    2. Is 1-dimensional
    3. No NaN or inf values
    4. All values are in [0, 1]

    Returns the validated array as a numpy float array.
    """
    p = np.asarray(y_proba, dtype=float)

    if p.ndim != 1:
        raise ValueError(f"y_proba must be 1-dimensional, got shape {p.shape}")

    if len(p) == 0:
        raise ValueError("y_proba is empty — need at least one sample.")

    if np.any(np.isnan(p)):
        n_nan = int(np.isnan(p).sum())
        raise ValueError(
            f"y_proba contains {n_nan} NaN value(s). Clean your predictions before tuning."
        )

    if np.any(np.isinf(p)):
        raise ValueError(
            "y_proba contains inf/-inf values. Probabilities must be finite numbers in [0, 1]."
        )

    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(
            f"y_proba values must be in [0, 1], got range [{p.min():.4f}, {p.max():.4f}]."
        )

    return p


def validate_same_length(y_true: NDArray, y_proba: NDArray) -> None:  # type: ignore[type-arg]
    """Check that y_true and y_proba have the same length."""
    if len(y_true) != len(y_proba):
        raise ValueError(
            f"y_true and y_proba must have the same length, got {len(y_true)} and {len(y_proba)}"
        )


def validate_threshold(threshold: float) -> float:
    """Validate a single threshold value is a finite number in (0, 1)."""
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be between 0 and 1 (exclusive), got {threshold}")
    return float(threshold)
