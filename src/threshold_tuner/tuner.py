"""
ThresholdTuner — the core class that sweeps thresholds to find the best one.

Two main methods:
    tune()    — you already have predicted probabilities, just optimize
    tune_cv() — cross-validated: fits the model K times, collects out-of-fold
                probabilities, then optimizes on the full OOF set

Usage:
    from threshold_tuner import ThresholdTuner, cost_objective

    tuner = ThresholdTuner(cost_objective, cost_fn=5000, cost_fp=50)
    result = tuner.tune(y_val, y_val_proba)
    print(result.summary())
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from threshold_tuner._validation import (
    validate_binary_labels,
    validate_probabilities,
    validate_same_length,
)
from threshold_tuner.objectives import (
    cost_objective,
    intervention_cost_objective,
    metric_objective,
)
from threshold_tuner.result import ThresholdResult

# String shortcuts so users can write ThresholdTuner("f1") or ThresholdTuner("cost")
_OBJECTIVE_SHORTCUTS: dict[str, Callable[..., float]] = {
    "cost": cost_objective,
    "intervention_cost": intervention_cost_objective,
    "f1": lambda y, p, t, **kw: metric_objective(y, p, t, metric="f1", **kw),
    "precision": lambda y, p, t, **kw: metric_objective(y, p, t, metric="precision", **kw),
    "recall": lambda y, p, t, **kw: metric_objective(y, p, t, metric="recall", **kw),
}


class ThresholdTuner:
    """Find the best classification threshold by sweeping candidates.

    Parameters
    ----------
    objective : callable or str
        The function to maximize. Can be:
        - A string shortcut: "cost", "intervention_cost", "f1", "precision", "recall"
        - A built-in function: cost_objective, intervention_cost_objective, metric_objective
        - Any custom callable with signature (y_true, y_proba, threshold, **kwargs) -> float

        Convention: higher return value = better. If your function returns
        a cost, negate it so argmax finds the minimum cost.

    thresholds : array-like, optional
        Thresholds to evaluate. Default: 99 evenly spaced values from 0.01 to 0.99.

    **objective_kwargs
        Extra keyword arguments passed to the objective function on every call.
        Example: ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
    """

    def __init__(
        self,
        objective: str | Callable[..., float],
        thresholds: NDArray[np.floating] | Sequence[float] | None = None,
        **objective_kwargs: float,
    ) -> None:
        # Resolve string shortcuts to actual functions
        if isinstance(objective, str):
            if objective not in _OBJECTIVE_SHORTCUTS:
                raise ValueError(
                    f"Unknown objective '{objective}'. "
                    f"Choose from: {list(_OBJECTIVE_SHORTCUTS.keys())} "
                    f"or pass a callable."
                )
            self._objective = _OBJECTIVE_SHORTCUTS[objective]
            self._objective_name = objective
        else:
            if not callable(objective):
                raise TypeError(f"objective must be a callable or string, got {type(objective)}")
            self._objective = objective
            # Try to get a readable name from the function
            self._objective_name = getattr(objective, "__name__", "custom")

        if thresholds is not None:
            self._thresholds = np.asarray(thresholds, dtype=float)
        else:
            self._thresholds = np.arange(0.01, 1.00, 0.01)

        self._objective_kwargs = objective_kwargs

    def tune(self, y_true: NDArray, y_proba: NDArray) -> ThresholdResult:  # type: ignore[type-arg]
        """Sweep thresholds and return the best one.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            True binary labels (0 or 1).
        y_proba : array-like of shape (n_samples,)
            Predicted probabilities for the positive class.

        Returns
        -------
        ThresholdResult
            Immutable result containing the optimal threshold,
            objective value, confusion matrix, metrics, and sweep data.
        """
        y_true = validate_binary_labels(y_true)
        y_proba = validate_probabilities(y_proba)
        validate_same_length(y_true, y_proba)

        # Evaluate objective at every threshold
        scores = np.array(
            [
                self._objective(y_true, y_proba, t, **self._objective_kwargs)
                for t in self._thresholds
            ]
        )

        # Find the best (highest score = best)
        best_idx = int(np.argmax(scores))
        best_threshold = self._thresholds[best_idx]
        best_score = scores[best_idx]

        # Compute confusion matrix and metrics at the optimal threshold
        y_pred = (y_proba >= best_threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        auc = roc_auc_score(y_true, y_proba)

        return ThresholdResult(
            threshold=float(best_threshold),
            objective_value=float(best_score),
            objective_name=self._objective_name,
            confusion={"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
            metrics={
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "auc": float(auc),
            },
            all_thresholds=self._thresholds.copy(),
            all_scores=scores.copy(),
        )

    def tune_cv(
        self,
        X: NDArray,  # type: ignore[type-arg]
        y: NDArray,  # type: ignore[type-arg]
        estimator: object,
        cv: int = 5,
        random_state: int | None = 42,
    ) -> ThresholdResult:
        """Cross-validated threshold tuning.

        Instead of optimizing on a single validation split (which risks
        overfitting the threshold), this method:

        1. Splits the data into K folds
        2. For each fold, fits the estimator and collects out-of-fold probabilities
        3. Combines all out-of-fold probabilities into one set
        4. Runs tune() on that combined set

        This gives a threshold that generalizes better because every sample's
        probability was predicted when that sample was NOT in the training set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            True binary labels.
        estimator : sklearn-compatible estimator
            Must implement fit() and predict_proba(). A fresh clone is used
            for each fold, so the original estimator is not modified.
        cv : int, optional
            Number of cross-validation folds. Default 5.
        random_state : int or None, optional
            Random seed for the cross-validation split. Default 42.
            Set to None for non-deterministic splits.

        Returns
        -------
        ThresholdResult
            Result based on out-of-fold predictions across all folds.
        """
        from sklearn.base import clone

        y = validate_binary_labels(y)
        X = np.asarray(X)

        oof_proba = np.zeros(len(y))
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]

            # Clone to avoid mutating the user's estimator
            model = clone(estimator)
            model.fit(X_train, y_train)
            oof_proba[val_idx] = model.predict_proba(X_val)[:, 1]

        return self.tune(y, oof_proba)
