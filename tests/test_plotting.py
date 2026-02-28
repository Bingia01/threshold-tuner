"""Tests for plotting functions.

These tests verify that plots are created without errors.
We don't check visual correctness — just that the functions
return valid matplotlib Figure objects.
"""

import matplotlib
import pytest

# Use non-interactive backend so tests don't pop up windows
matplotlib.use("Agg")

from threshold_tuner.plotting import (
    plot_cost_curve,
    plot_sensitivity,
    plot_threshold_comparison,
)
from threshold_tuner.tuner import ThresholdTuner


@pytest.fixture
def f1_result(y_true_balanced, y_proba_good):
    """A ThresholdResult from F1 optimization."""
    tuner = ThresholdTuner("f1")
    return tuner.tune(y_true_balanced, y_proba_good)


@pytest.fixture
def cost_result(y_true_balanced, y_proba_good):
    """A ThresholdResult from cost optimization."""
    tuner = ThresholdTuner("cost", cost_fn=1000, cost_fp=10)
    return tuner.tune(y_true_balanced, y_proba_good)


@pytest.fixture
def sensitivity_df(y_true_balanced, y_proba_good):
    """A sensitivity analysis DataFrame."""
    from threshold_tuner.objectives import cost_objective
    from threshold_tuner.sensitivity import sensitivity_analysis

    return sensitivity_analysis(
        y_true_balanced,
        y_proba_good,
        objective=cost_objective,
        param_name="cost_fn",
        param_values=[100, 500, 1000, 5000],
        cost_fp=10,
    )


class TestPlotCostCurve:
    def test_returns_figure(self, f1_result):
        fig = plot_cost_curve(f1_result)
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_custom_figsize(self, f1_result):
        fig = plot_cost_curve(f1_result, figsize=(8, 4))
        assert isinstance(fig, matplotlib.figure.Figure)


class TestPlotThresholdComparison:
    def test_returns_figure(self, f1_result, cost_result):
        fig = plot_threshold_comparison({"F1": f1_result, "Cost": cost_result})
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_single_result(self, f1_result):
        fig = plot_threshold_comparison({"F1": f1_result})
        assert isinstance(fig, matplotlib.figure.Figure)


class TestPlotSensitivity:
    def test_returns_figure(self, sensitivity_df):
        fig = plot_sensitivity(sensitivity_df, "cost_fn")
        assert isinstance(fig, matplotlib.figure.Figure)
