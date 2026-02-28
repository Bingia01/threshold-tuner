"""Tests for objective functions."""

import numpy as np
import pytest

from threshold_tuner.objectives import (
    _f1_fast_path,
    cost_objective,
    intervention_cost_objective,
    metric_objective,
)


class TestCostObjective:
    """Tests for the simple FN*C_FN + FP*C_FP cost model."""

    def test_perfect_predictions_zero_cost(self, y_true_balanced):
        """Perfect probabilities should yield zero cost at the right threshold."""
        # Perfect separation: negatives at 0.0, positives at 1.0
        y_proba = y_true_balanced.astype(float)
        score = cost_objective(y_true_balanced, y_proba, 0.5, cost_fn=100, cost_fp=10)
        assert score == 0.0  # no FP, no FN → cost = 0 → return 0

    def test_high_cost_fn_favors_low_threshold(self, y_true_balanced, y_proba_good):
        """When FN costs much more than FP, the best threshold should be low
        (catch more positives, accept more false alarms)."""
        # Low threshold = more positives predicted = fewer FN
        score_low = cost_objective(y_true_balanced, y_proba_good, 0.2, cost_fn=10000, cost_fp=1)
        score_high = cost_objective(y_true_balanced, y_proba_good, 0.8, cost_fn=10000, cost_fp=1)
        # Lower threshold should be better (higher score = less negative)
        assert score_low > score_high

    def test_high_cost_fp_favors_high_threshold(self, y_true_balanced, y_proba_good):
        """When FP costs much more than FN, the best threshold should be high."""
        score_low = cost_objective(y_true_balanced, y_proba_good, 0.2, cost_fn=1, cost_fp=10000)
        score_high = cost_objective(y_true_balanced, y_proba_good, 0.8, cost_fn=1, cost_fp=10000)
        assert score_high > score_low

    def test_returns_negative(self, y_true_balanced, y_proba_good):
        """Cost objective should return non-positive values (negative cost)."""
        score = cost_objective(y_true_balanced, y_proba_good, 0.5, cost_fn=100, cost_fp=100)
        assert score <= 0.0


class TestInterventionCostObjective:
    """Tests for the intervention-effectiveness cost model."""

    def test_higher_effectiveness_lower_cost(self, y_true_balanced, y_proba_good):
        """More effective interventions should yield lower total cost (higher score)."""
        score_low_eff = intervention_cost_objective(
            y_true_balanced,
            y_proba_good,
            0.4,
            call_cost=5,
            noshow_cost=250,
            effectiveness=0.1,
        )
        score_high_eff = intervention_cost_objective(
            y_true_balanced,
            y_proba_good,
            0.4,
            call_cost=5,
            noshow_cost=250,
            effectiveness=0.9,
        )
        # Higher effectiveness → less remaining loss → better score
        assert score_high_eff > score_low_eff

    def test_zero_effectiveness_equals_no_prevention(self, y_true_balanced, y_proba_good):
        """With effectiveness=0, flagging doesn't prevent any losses."""
        score = intervention_cost_objective(
            y_true_balanced,
            y_proba_good,
            0.5,
            call_cost=5,
            noshow_cost=250,
            effectiveness=0.0,
        )
        # All positives (both flagged and unflagged) still incur noshow_cost
        assert score < 0


class TestMetricObjective:
    """Tests for the metric-maximization objective."""

    def test_f1_between_zero_and_one(self, y_true_balanced, y_proba_good):
        """F1 score should be in [0, 1]."""
        score = metric_objective(y_true_balanced, y_proba_good, 0.5, metric="f1")
        assert 0.0 <= score <= 1.0

    def test_good_proba_high_f1(self, y_true_balanced, y_proba_good):
        """Good probabilities should yield a reasonable F1."""
        score = metric_objective(y_true_balanced, y_proba_good, 0.5, metric="f1")
        assert score > 0.7  # should be decent with well-separated proba

    def test_recall_at_zero_threshold(self, y_true_balanced, y_proba_good):
        """Predicting everything positive (threshold near 0) should give recall ~1."""
        score = metric_objective(y_true_balanced, y_proba_good, 0.01, metric="recall")
        assert score > 0.95

    def test_unknown_metric_raises(self, y_true_balanced, y_proba_good):
        """Passing an unknown metric name should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown metric"):
            metric_objective(y_true_balanced, y_proba_good, 0.5, metric="roc_auc")


class TestF1FastPath:
    """Tests for the vectorized F1 computation."""

    def test_fast_path_matches_slow(self, y_true_balanced, y_proba_good):
        """Fast path F1 values should closely match per-threshold f1_score calls."""
        from sklearn.metrics import f1_score

        thresholds = np.arange(0.1, 0.9, 0.1)
        fast_f1 = _f1_fast_path(y_true_balanced, y_proba_good, thresholds)

        for i, t in enumerate(thresholds):
            y_pred = (y_proba_good >= t).astype(int)
            slow_f1 = f1_score(y_true_balanced, y_pred, zero_division=0)
            # Allow small interpolation error
            assert abs(fast_f1[i] - slow_f1) < 0.05, (
                f"Mismatch at threshold {t:.2f}: fast={fast_f1[i]:.4f} vs slow={slow_f1:.4f}"
            )
