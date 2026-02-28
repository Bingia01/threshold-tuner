"""
ThresholdResult — immutable container for threshold tuning results.

Every call to ThresholdTuner.tune() returns one of these. It holds
the optimal threshold, the objective score at that threshold, full
confusion matrix breakdown, standard metrics, and the raw sweep data
so you can plot or inspect anything downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ThresholdResult:
    """Immutable result of a threshold optimization run.

    Attributes
    ----------
    threshold : float
        The optimal threshold that maximizes the objective.
    objective_value : float
        The objective function's value at the optimal threshold.
        Convention: higher is always better (cost objectives return
        negative cost so that argmax still works).
    objective_name : str
        Human-readable name of the objective (e.g. "cost", "f1").
    confusion : dict
        Confusion matrix counts: {"tp", "fp", "tn", "fn"}.
    metrics : dict
        Standard classification metrics at the optimal threshold:
        {"precision", "recall", "f1", "auc"}.
    all_thresholds : np.ndarray
        Every threshold that was evaluated during the sweep.
    all_scores : np.ndarray
        The objective value at each threshold in all_thresholds.
    """

    threshold: float
    objective_value: float
    objective_name: str
    confusion: dict[str, int]
    metrics: dict[str, float]
    all_thresholds: NDArray[np.floating]
    all_scores: NDArray[np.floating]

    def summary(self) -> str:
        """Return a human-readable summary of the result."""
        lines = [
            f"Threshold Optimization Result ({self.objective_name})",
            "=" * 50,
            f"Optimal threshold:  {self.threshold:.4f}",
            f"Objective value:    {self.objective_value:.4f}",
            "",
            "Confusion matrix:",
            f"  TP={self.confusion['tp']:,}  FP={self.confusion['fp']:,}",
            f"  FN={self.confusion['fn']:,}  TN={self.confusion['tn']:,}",
            "",
            "Metrics at optimal threshold:",
            f"  Precision: {self.metrics['precision']:.4f}",
            f"  Recall:    {self.metrics['recall']:.4f}",
            f"  F1:        {self.metrics['f1']:.4f}",
            f"  AUC:       {self.metrics['auc']:.4f}",
            "",
            f"Thresholds evaluated: {len(self.all_thresholds)}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Convert to a plain dict (e.g. for JSON serialization)."""
        return {
            "threshold": self.threshold,
            "objective_value": self.objective_value,
            "objective_name": self.objective_name,
            "confusion": dict(self.confusion),
            "metrics": dict(self.metrics),
            "all_thresholds": self.all_thresholds.tolist(),
            "all_scores": self.all_scores.tolist(),
        }

    def __repr__(self) -> str:
        return (
            f"ThresholdResult(threshold={self.threshold:.4f}, "
            f"{self.objective_name}={self.objective_value:.4f}, "
            f"precision={self.metrics['precision']:.3f}, "
            f"recall={self.metrics['recall']:.3f}, "
            f"f1={self.metrics['f1']:.3f})"
        )
