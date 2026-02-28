"""
Sensitivity analysis — how does the optimal threshold change
when you vary one parameter of the objective function?

This is critical for real-world use because business parameters
(costs, effectiveness rates) are often *estimates*. Stakeholders
need to see whether the recommendation is robust or fragile.

Example: "If our intervention effectiveness is 20% instead of 30%,
does the optimal threshold change dramatically?"
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from threshold_tuner._validation import (
    validate_binary_labels,
    validate_probabilities,
    validate_same_length,
)
from threshold_tuner.tuner import ThresholdTuner


def sensitivity_analysis(
    y_true: NDArray,  # type: ignore[type-arg]
    y_proba: NDArray,  # type: ignore[type-arg]
    objective: str | Callable[..., float],
    param_name: str,
    param_values: Sequence[float],
    thresholds: NDArray[np.floating] | Sequence[float] | None = None,
    **base_kwargs: float,
) -> pd.DataFrame:
    """Sweep one objective parameter and track how the optimal threshold moves.

    For each value of the swept parameter, runs a full threshold optimization
    and records the optimal threshold, objective value, and standard metrics.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_proba : array-like
        Predicted probabilities for the positive class.
    objective : callable or str
        Objective function (same as ThresholdTuner accepts).
    param_name : str
        Name of the objective parameter to sweep (e.g., "cost_fn",
        "effectiveness", "cost_fp").
    param_values : sequence of float
        Values to try for that parameter.
    thresholds : array-like, optional
        Thresholds to evaluate at each step. Default: 0.01 to 0.99.
    **base_kwargs
        Other objective parameters that stay fixed. The swept parameter
        will override whatever value is in base_kwargs.

    Returns
    -------
    pd.DataFrame
        One row per param_value with columns:
        [param_value, optimal_threshold, objective_value,
         precision, recall, f1, tp, fp, tn, fn]

    Example
    -------
        from threshold_tuner import sensitivity_analysis, cost_objective

        df = sensitivity_analysis(
            y_true, y_proba,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=[1000, 2000, 5000, 10000],
            cost_fp=50,
        )
        print(df)
    """
    # Validate once before the sweep loop
    y_true_arr = validate_binary_labels(y_true)
    y_proba_arr = validate_probabilities(y_proba)
    validate_same_length(y_true_arr, y_proba_arr)

    results = []

    for val in param_values:
        # Build kwargs for this run: base params + override the swept param
        run_kwargs = dict(base_kwargs)
        run_kwargs[param_name] = val

        tuner = ThresholdTuner(
            objective=objective,
            thresholds=thresholds,
            **run_kwargs,
        )
        result = tuner.tune(y_true_arr, y_proba_arr)

        results.append(
            {
                "param_value": val,
                "optimal_threshold": result.threshold,
                "objective_value": result.objective_value,
                "precision": result.metrics["precision"],
                "recall": result.metrics["recall"],
                "f1": result.metrics["f1"],
                "tp": result.confusion["tp"],
                "fp": result.confusion["fp"],
                "tn": result.confusion["tn"],
                "fn": result.confusion["fn"],
            }
        )

    return pd.DataFrame(results)
