"""Tests for ThresholdTuner class."""

import numpy as np
import pytest

from threshold_tuner.objectives import cost_objective
from threshold_tuner.result import ThresholdResult
from threshold_tuner.tuner import ThresholdTuner


class TestTunerBasics:
    """Basic ThresholdTuner functionality."""

    def test_tune_returns_threshold_result(self, y_true_balanced, y_proba_good):
        """tune() should return a ThresholdResult object."""
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert isinstance(result, ThresholdResult)

    def test_threshold_in_valid_range(self, y_true_balanced, y_proba_good):
        """Optimal threshold should be between 0 and 1."""
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert 0.0 < result.threshold < 1.0

    def test_confusion_matrix_sums_correctly(self, y_true_balanced, y_proba_good):
        """TP + FP + TN + FN should equal the total number of samples."""
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y_true_balanced, y_proba_good)
        total = sum(result.confusion.values())
        assert total == len(y_true_balanced)

    def test_all_scores_same_length_as_thresholds(self, y_true_balanced, y_proba_good):
        """all_scores and all_thresholds should have the same length."""
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert len(result.all_scores) == len(result.all_thresholds)

    def test_mismatched_lengths_raises(self):
        """y_true and y_proba with different lengths should raise ValueError."""
        tuner = ThresholdTuner("f1")
        with pytest.raises(ValueError, match="same length"):
            tuner.tune(np.array([0, 1, 1]), np.array([0.5, 0.6]))


class TestTunerObjectives:
    """Test tuner with different objectives."""

    def test_string_shortcut_f1(self, y_true_balanced, y_proba_good):
        """String shortcut 'f1' should work."""
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert result.objective_name == "f1"
        assert result.metrics["f1"] > 0.7

    def test_string_shortcut_cost(self, y_true_balanced, y_proba_good):
        """String shortcut 'cost' should work with kwargs."""
        tuner = ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert result.objective_name == "cost"

    def test_callable_objective(self, y_true_balanced, y_proba_good):
        """Passing a callable directly should work."""
        tuner = ThresholdTuner(cost_objective, cost_fn=100, cost_fp=10)
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert result.objective_name == "cost_objective"

    def test_custom_callable(self, y_true_balanced, y_proba_good):
        """A user-defined function should work as objective."""

        def my_objective(y_true, y_proba, threshold):
            y_pred = (y_proba >= threshold).astype(int)
            # Simple: maximize number of correct predictions
            return (y_true == y_pred).sum()

        tuner = ThresholdTuner(my_objective)
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert result.threshold > 0

    def test_unknown_string_raises(self):
        """An unknown string shortcut should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown objective"):
            ThresholdTuner("nonexistent")

    def test_non_callable_raises(self):
        """Passing a non-callable should raise TypeError."""
        with pytest.raises(TypeError, match="callable"):
            ThresholdTuner(42)


class TestTunerCustomThresholds:
    """Test tuner with user-supplied thresholds."""

    def test_custom_thresholds(self, y_true_balanced, y_proba_good):
        """Custom thresholds should be respected."""
        custom = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        tuner = ThresholdTuner("f1", thresholds=custom)
        result = tuner.tune(y_true_balanced, y_proba_good)
        assert result.threshold in custom
        assert len(result.all_thresholds) == 5


class TestTunerCV:
    """Tests for cross-validated threshold tuning."""

    def test_tune_cv_returns_result(self):
        """tune_cv should return a ThresholdResult."""
        from sklearn.datasets import make_classification
        from sklearn.linear_model import LogisticRegression

        X, y = make_classification(n_samples=200, n_features=5, random_state=42, flip_y=0.1)
        tuner = ThresholdTuner("f1")
        result = tuner.tune_cv(X, y, LogisticRegression(), cv=3)
        assert isinstance(result, ThresholdResult)
        assert 0.0 < result.threshold < 1.0

    def test_tune_cv_uses_oof(self):
        """tune_cv threshold should potentially differ from single-split tune."""
        from sklearn.datasets import make_classification
        from sklearn.linear_model import LogisticRegression

        X, y = make_classification(n_samples=300, n_features=5, random_state=42, flip_y=0.2)
        tuner = ThresholdTuner("f1")
        result = tuner.tune_cv(X, y, LogisticRegression(), cv=5)
        # Just verify it completes and returns a valid result
        assert result.metrics["f1"] > 0.0
