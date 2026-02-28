"""
Objective functions for threshold optimization.

Each function follows the same signature:
    objective(y_true, y_proba, threshold, **kwargs) -> float

Convention: higher return value = better. Cost-based objectives
return *negative* cost so that argmax picks the lowest-cost threshold.

Three built-in objectives:
    1. cost_objective        — simple FN*C_FN + FP*C_FP cost model
    2. intervention_cost     — includes intervention effectiveness
    3. metric_objective      — maximize any sklearn-style metric (f1, recall, etc.)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def _safe_confusion(
    y_true: NDArray,
    y_pred: NDArray,  # type: ignore[type-arg]
) -> tuple[int, int, int, int]:
    """Extract TP, FP, TN, FN from confusion matrix, handling edge cases."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return int(tp), int(fp), int(tn), int(fn)


def cost_objective(
    y_true: NDArray,  # type: ignore[type-arg]
    y_proba: NDArray,  # type: ignore[type-arg]
    threshold: float,
    *,
    cost_fn: float = 1.0,
    cost_fp: float = 1.0,
) -> float:
    """
    Minimize total misclassification cost: FN * cost_fn + FP * cost_fp.

    This is the simplest cost model. Use it when you know the dollar cost
    of a false negative (missed positive) versus a false positive (false alarm).

    Parameters
    ----------
    y_true : array-like
        True binary labels (0 or 1).
    y_proba : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Classification threshold to evaluate.
    cost_fn : float
        Cost of each false negative (missed positive). Default 1.0.
    cost_fp : float
        Cost of each false positive (false alarm). Default 1.0.

    Returns
    -------
    float
        Negative total cost (higher = better, so argmax finds minimum cost).

    Example
    -------
    In insurance: missing a real claim (FN) costs $5000 on average,
    investigating a false alarm (FP) costs $50.

        cost_objective(y_true, y_proba, 0.3, cost_fn=5000, cost_fp=50)
    """
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tp, fp, tn, fn = _safe_confusion(y_true, y_pred)

    total_cost = fn * cost_fn + fp * cost_fp

    # Return negative cost so that higher = better
    return -total_cost


def intervention_cost_objective(
    y_true: NDArray,  # type: ignore[type-arg]
    y_proba: NDArray,  # type: ignore[type-arg]
    threshold: float,
    *,
    call_cost: float = 5.0,
    noshow_cost: float = 250.0,
    effectiveness: float = 0.30,
) -> float:
    """
    Minimize total cost in an intervention scenario.

    This models a real-world workflow: when you flag a case (predict positive),
    you take an action (e.g., phone call) that costs `call_cost` and prevents
    a fraction (`effectiveness`) of the true positives from becoming losses.

    Total cost = (flagged * call_cost)
               + (unflagged_positives * noshow_cost)
               + (flagged_positives * (1 - effectiveness) * noshow_cost)

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_proba : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Classification threshold.
    call_cost : float
        Cost per flagged case (intervention cost). Default 5.0.
    noshow_cost : float
        Cost per unresolved positive case (loss amount). Default 250.0.
    effectiveness : float
        Fraction of flagged positives that the intervention prevents
        (0.0 = intervention never works, 1.0 = always works). Default 0.30.

    Returns
    -------
    float
        Negative total cost (higher = better).
    """
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tp, fp, tn, fn = _safe_confusion(y_true, y_pred)

    n_flagged = tp + fp
    n_unflagged_positives = fn  # true positives we missed entirely
    n_flagged_positives = tp  # true positives we flagged (some prevented)

    # Cost breakdown
    intervention_costs = n_flagged * call_cost
    remaining_loss_costs = (
        n_unflagged_positives + n_flagged_positives * (1 - effectiveness)
    ) * noshow_cost
    total_cost = intervention_costs + remaining_loss_costs

    return -total_cost


def metric_objective(
    y_true: NDArray,  # type: ignore[type-arg]
    y_proba: NDArray,  # type: ignore[type-arg]
    threshold: float,
    *,
    metric: str = "f1",
) -> float:
    """
    Maximize a standard classification metric.

    Supported metrics: "f1", "precision", "recall".

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_proba : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Classification threshold.
    metric : str
        Which metric to maximize. One of "f1", "precision", "recall".

    Returns
    -------
    float
        The metric value (higher = better, no sign flip needed).
    """
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)

    metric_funcs = {
        "f1": f1_score,
        "precision": precision_score,
        "recall": recall_score,
    }

    if metric not in metric_funcs:
        raise ValueError(f"Unknown metric '{metric}'. Choose from: {list(metric_funcs.keys())}")

    return float(metric_funcs[metric](y_true, y_pred, zero_division=0))


def _f1_fast_path(
    y_true: NDArray,  # type: ignore[type-arg]
    y_proba: NDArray,  # type: ignore[type-arg]
    thresholds: NDArray[np.floating],
) -> NDArray[np.floating]:
    """
    Compute F1 at all thresholds in one pass using precision_recall_curve.

    Instead of calling f1_score() N times (one per threshold), this uses
    sklearn's precision_recall_curve which computes precision and recall
    at every unique probability threshold in a single vectorized sweep.

    We then interpolate to get F1 at the specific thresholds we want.

    Returns
    -------
    np.ndarray
        F1 score at each threshold in `thresholds`.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    prec_curve, rec_curve, thresh_curve = precision_recall_curve(y_true, y_proba)

    # precision_recall_curve returns one more element for prec/rec than for thresholds
    # thresh_curve has len N-1 where prec_curve/rec_curve have len N
    prec_at_thresh = prec_curve[:-1]
    rec_at_thresh = rec_curve[:-1]
    f1_at_thresh = 2 * (prec_at_thresh * rec_at_thresh) / (prec_at_thresh + rec_at_thresh + 1e-10)

    # Interpolate: thresh_curve is sorted ascending, our thresholds may differ
    # Use searchsorted to find nearest threshold
    f1_values = np.zeros(len(thresholds))
    for i, t in enumerate(thresholds):
        # Find the closest threshold in the PR curve
        idx = np.searchsorted(thresh_curve, t, side="right") - 1
        idx = np.clip(idx, 0, len(f1_at_thresh) - 1)
        f1_values[i] = f1_at_thresh[idx]

    return f1_values
