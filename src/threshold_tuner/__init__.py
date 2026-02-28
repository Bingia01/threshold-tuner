"""
threshold-tuner: Cost-aware threshold optimization for binary classifiers.

Quick start:
    from threshold_tuner import ThresholdTuner

    # F1-optimal threshold
    tuner = ThresholdTuner("f1")
    result = tuner.tune(y_true, y_proba)
    print(result.summary())

    # Cost-sensitive threshold
    tuner = ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
    result = tuner.tune(y_true, y_proba)
"""

from threshold_tuner._version import __version__
from threshold_tuner.calibration import CalibratedScorer
from threshold_tuner.objectives import (
    cost_objective,
    intervention_cost_objective,
    metric_objective,
)
from threshold_tuner.plotting import (
    plot_cost_curve,
    plot_sensitivity,
    plot_threshold_comparison,
)
from threshold_tuner.result import ThresholdResult
from threshold_tuner.sensitivity import sensitivity_analysis
from threshold_tuner.tuner import ThresholdTuner

__all__ = [
    "__version__",
    "ThresholdTuner",
    "ThresholdResult",
    "cost_objective",
    "intervention_cost_objective",
    "metric_objective",
    "CalibratedScorer",
    "sensitivity_analysis",
    "plot_cost_curve",
    "plot_threshold_comparison",
    "plot_sensitivity",
]
