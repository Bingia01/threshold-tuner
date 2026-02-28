"""
Tests for input validation and edge cases.

Tests the _validation module directly AND tests that validation
errors surface correctly through the public API (ThresholdTuner,
CalibratedScorer, sensitivity_analysis).
"""

import numpy as np
import pytest

from threshold_tuner import (
    CalibratedScorer,
    ThresholdTuner,
    cost_objective,
    plot_cost_curve,
    sensitivity_analysis,
)
from threshold_tuner._validation import (
    validate_binary_labels,
    validate_probabilities,
    validate_same_length,
    validate_threshold,
)

# ──────────────────────────────────────────────────────────────
# validate_binary_labels
# ──────────────────────────────────────────────────────────────


class TestValidateBinaryLabels:
    def test_valid_input(self):
        y = np.array([0, 1, 1, 0, 1])
        result = validate_binary_labels(y)
        np.testing.assert_array_equal(result, y)

    def test_valid_list_input(self):
        """Lists should be accepted and converted to arrays."""
        result = validate_binary_labels([0, 1, 0, 1])
        assert isinstance(result, np.ndarray)
        assert len(result) == 4

    def test_empty_array(self):
        with pytest.raises(ValueError, match="empty"):
            validate_binary_labels(np.array([]))

    def test_2d_array(self):
        with pytest.raises(ValueError, match="1-dimensional"):
            validate_binary_labels(np.array([[0, 1], [1, 0]]))

    def test_non_binary_values(self):
        with pytest.raises(ValueError, match="only 0 and 1"):
            validate_binary_labels(np.array([0, 1, 2, 3]))

    def test_float_labels_that_are_binary(self):
        """0.0 and 1.0 should be accepted as valid binary labels."""
        result = validate_binary_labels(np.array([0.0, 1.0, 0.0, 1.0]))
        assert len(result) == 4

    def test_all_zeros(self):
        with pytest.raises(ValueError, match="only 0s"):
            validate_binary_labels(np.array([0, 0, 0, 0]))

    def test_all_ones(self):
        with pytest.raises(ValueError, match="only 1s"):
            validate_binary_labels(np.array([1, 1, 1, 1]))

    def test_negative_values(self):
        with pytest.raises(ValueError, match="only 0 and 1"):
            validate_binary_labels(np.array([-1, 0, 1]))

    def test_string_labels(self):
        """String labels should fail clearly."""
        with pytest.raises((ValueError, TypeError)):
            validate_binary_labels(np.array(["yes", "no", "yes"]))


# ──────────────────────────────────────────────────────────────
# validate_probabilities
# ──────────────────────────────────────────────────────────────


class TestValidateProbabilities:
    def test_valid_input(self):
        p = np.array([0.1, 0.5, 0.9])
        result = validate_probabilities(p)
        np.testing.assert_array_almost_equal(result, p)

    def test_valid_boundary_values(self):
        """Exact 0.0 and 1.0 should be accepted."""
        result = validate_probabilities(np.array([0.0, 0.5, 1.0]))
        assert result[0] == 0.0
        assert result[2] == 1.0

    def test_empty_array(self):
        with pytest.raises(ValueError, match="empty"):
            validate_probabilities(np.array([]))

    def test_2d_array(self):
        with pytest.raises(ValueError, match="1-dimensional"):
            validate_probabilities(np.array([[0.1, 0.2], [0.3, 0.4]]))

    def test_nan_values(self):
        with pytest.raises(ValueError, match="NaN"):
            validate_probabilities(np.array([0.1, np.nan, 0.9]))

    def test_multiple_nans(self):
        """Error message should report count of NaN values."""
        with pytest.raises(ValueError, match="3 NaN"):
            validate_probabilities(np.array([np.nan, np.nan, np.nan]))

    def test_inf_values(self):
        with pytest.raises(ValueError, match="inf"):
            validate_probabilities(np.array([0.1, np.inf, 0.9]))

    def test_negative_inf(self):
        with pytest.raises(ValueError, match="inf"):
            validate_probabilities(np.array([0.1, -np.inf, 0.9]))

    def test_negative_values(self):
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            validate_probabilities(np.array([-0.1, 0.5, 0.9]))

    def test_greater_than_one(self):
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            validate_probabilities(np.array([0.1, 0.5, 1.1]))

    def test_list_input(self):
        """Lists should be accepted and converted."""
        result = validate_probabilities([0.1, 0.5, 0.9])
        assert isinstance(result, np.ndarray)


# ──────────────────────────────────────────────────────────────
# validate_same_length
# ──────────────────────────────────────────────────────────────


class TestValidateSameLength:
    def test_same_length(self):
        # Should not raise
        validate_same_length(np.array([0, 1]), np.array([0.1, 0.9]))

    def test_different_length(self):
        with pytest.raises(ValueError, match="same length"):
            validate_same_length(np.array([0, 1, 0]), np.array([0.1, 0.9]))


# ──────────────────────────────────────────────────────────────
# validate_threshold
# ──────────────────────────────────────────────────────────────


class TestValidateThreshold:
    def test_valid_threshold(self):
        assert validate_threshold(0.5) == 0.5

    def test_valid_near_boundaries(self):
        assert validate_threshold(0.001) == 0.001
        assert validate_threshold(0.999) == 0.999

    def test_nan(self):
        with pytest.raises(ValueError, match="finite"):
            validate_threshold(float("nan"))

    def test_inf(self):
        with pytest.raises(ValueError, match="finite"):
            validate_threshold(float("inf"))

    def test_zero(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            validate_threshold(0.0)

    def test_one(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            validate_threshold(1.0)

    def test_negative(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            validate_threshold(-0.5)

    def test_greater_than_one(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            validate_threshold(1.5)


# ──────────────────────────────────────────────────────────────
# Edge cases through ThresholdTuner.tune()
# ──────────────────────────────────────────────────────────────


class TestTunerEdgeCases:
    def test_nan_in_probabilities(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, np.nan, 0.8, 0.6])
        with pytest.raises(ValueError, match="NaN"):
            ThresholdTuner("f1").tune(y, p)

    def test_out_of_range_probabilities(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, 1.5, 0.8, 0.6])
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            ThresholdTuner("f1").tune(y, p)

    def test_single_class_labels(self):
        y = np.array([0, 0, 0, 0])
        p = np.array([0.2, 0.4, 0.6, 0.8])
        with pytest.raises(ValueError, match="only 0s"):
            ThresholdTuner("f1").tune(y, p)

    def test_non_binary_labels(self):
        y = np.array([0, 1, 2, 3])
        p = np.array([0.2, 0.4, 0.6, 0.8])
        with pytest.raises(ValueError, match="only 0 and 1"):
            ThresholdTuner("f1").tune(y, p)

    def test_length_mismatch(self):
        y = np.array([0, 1, 0])
        p = np.array([0.2, 0.4, 0.6, 0.8])
        with pytest.raises(ValueError, match="same length"):
            ThresholdTuner("f1").tune(y, p)

    def test_empty_arrays(self):
        with pytest.raises(ValueError):
            ThresholdTuner("f1").tune(np.array([]), np.array([]))

    def test_tiny_dataset(self):
        """Minimum viable dataset: 2 samples, one per class."""
        y = np.array([0, 1])
        p = np.array([0.3, 0.8])
        result = ThresholdTuner("f1").tune(y, p)
        assert 0.0 < result.threshold < 1.0
        assert result.metrics["f1"] >= 0.0

    def test_all_same_probability(self):
        """All predictions are 0.5 — should still work, just not well."""
        y = np.array([0, 0, 1, 1])
        p = np.array([0.5, 0.5, 0.5, 0.5])
        result = ThresholdTuner("f1").tune(y, p)
        # Should return a result even if the model has no signal
        assert isinstance(result.threshold, float)

    def test_perfect_separation(self):
        """Probabilities perfectly separate classes."""
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
        result = ThresholdTuner("f1").tune(y, p)
        assert result.metrics["f1"] == 1.0
        assert result.metrics["precision"] == 1.0
        assert result.metrics["recall"] == 1.0

    def test_unknown_objective_string(self):
        with pytest.raises(ValueError, match="Unknown objective"):
            ThresholdTuner("not_a_real_metric")

    def test_non_callable_objective(self):
        with pytest.raises(TypeError, match="callable or string"):
            ThresholdTuner(42)


# ──────────────────────────────────────────────────────────────
# Edge cases through CalibratedScorer
# ──────────────────────────────────────────────────────────────


class TestCalibrationEdgeCases:
    def test_nan_in_fit(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, np.nan, 0.8, 0.6])
        with pytest.raises(ValueError, match="NaN"):
            CalibratedScorer().fit(y, p)

    def test_empty_transform(self):
        """Fitting should work, transforming empty should fail."""
        cs = CalibratedScorer()
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.3, 0.7, 0.8])
        cs.fit(y, p)
        with pytest.raises(ValueError, match="empty"):
            cs.transform(np.array([]))

    def test_transform_before_fit(self):
        with pytest.raises(RuntimeError, match="fit"):
            CalibratedScorer().transform(np.array([0.5]))

    def test_single_class_in_fit(self):
        y = np.array([1, 1, 1, 1])
        p = np.array([0.5, 0.6, 0.7, 0.8])
        with pytest.raises(ValueError, match="only 1s"):
            CalibratedScorer().fit(y, p)


# ──────────────────────────────────────────────────────────────
# Edge cases through sensitivity_analysis
# ──────────────────────────────────────────────────────────────


class TestSensitivityEdgeCases:
    def test_nan_in_probabilities(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, np.nan, 0.8, 0.6])
        with pytest.raises(ValueError, match="NaN"):
            sensitivity_analysis(
                y,
                p,
                objective=cost_objective,
                param_name="cost_fn",
                param_values=[100, 200],
                cost_fp=50,
            )

    def test_single_class(self):
        y = np.array([0, 0, 0, 0])
        p = np.array([0.2, 0.3, 0.4, 0.5])
        with pytest.raises(ValueError, match="only 0s"):
            sensitivity_analysis(
                y,
                p,
                objective=cost_objective,
                param_name="cost_fn",
                param_values=[100],
                cost_fp=50,
            )


# ──────────────────────────────────────────────────────────────
# tune_cv reproducibility with random_state
# ──────────────────────────────────────────────────────────────


class TestTuneCVRandomState:
    def test_reproducible_with_same_seed(self):
        """Same random_state should produce identical results."""
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(0)
        X = rng.randn(100, 3)
        y = (X[:, 0] + rng.randn(100) * 0.5 > 0).astype(int)

        tuner = ThresholdTuner("f1")
        r1 = tuner.tune_cv(X, y, LogisticRegression(), cv=3, random_state=42)
        r2 = tuner.tune_cv(X, y, LogisticRegression(), cv=3, random_state=42)

        assert r1.threshold == r2.threshold
        assert r1.objective_value == r2.objective_value
        np.testing.assert_array_equal(r1.all_scores, r2.all_scores)

    def test_different_seed_may_differ(self):
        """Different random_state can produce different folds (and results)."""
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(0)
        X = rng.randn(100, 3)
        y = (X[:, 0] + rng.randn(100) * 0.5 > 0).astype(int)

        tuner = ThresholdTuner("f1")
        r1 = tuner.tune_cv(X, y, LogisticRegression(), cv=3, random_state=42)
        r2 = tuner.tune_cv(X, y, LogisticRegression(), cv=3, random_state=99)

        # Scores arrays may differ because different folds produce different OOF proba
        # (Not guaranteed to differ, but in practice they usually do)
        # We just verify both return valid results
        assert 0.0 < r1.threshold < 1.0
        assert 0.0 < r2.threshold < 1.0


# ──────────────────────────────────────────────────────────────
# Integration: calibrate -> tune -> plot (no crash)
# ──────────────────────────────────────────────────────────────


class TestIntegration:
    def test_calibrate_then_tune_then_plot(self):
        """Full pipeline: calibrate probabilities, tune threshold, plot result."""
        rng = np.random.RandomState(42)
        y = np.array([0] * 50 + [1] * 50)
        raw_proba = np.zeros(100)
        raw_proba[:50] = rng.beta(2, 8, size=50)
        raw_proba[50:] = rng.beta(8, 2, size=50)
        raw_proba = np.clip(raw_proba, 0.001, 0.999)

        # Step 1: Calibrate
        calibrator = CalibratedScorer()
        calibrated = calibrator.fit_transform(y, raw_proba)

        # Calibrated values should still be valid probabilities
        assert np.all(calibrated >= 0.0)
        assert np.all(calibrated <= 1.0)
        assert not np.any(np.isnan(calibrated))

        # Step 2: Tune
        tuner = ThresholdTuner("f1")
        result = tuner.tune(y, calibrated)

        assert 0.0 < result.threshold < 1.0
        assert result.metrics["f1"] > 0.0

        # Step 3: Plot (just verify no crash, don't display)
        import matplotlib

        matplotlib.use("Agg")  # Non-interactive backend

        fig = plot_cost_curve(result)
        assert fig is not None
        # Clean up
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_cost_tune_then_sensitivity(self):
        """Tune with cost objective, then run sensitivity analysis."""
        rng = np.random.RandomState(42)
        y = np.array([0] * 80 + [1] * 20)
        p = np.zeros(100)
        p[:80] = rng.beta(2, 8, size=80)
        p[80:] = rng.beta(6, 3, size=20)
        p = np.clip(p, 0.001, 0.999)

        # Tune
        tuner = ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
        result = tuner.tune(y, p)
        assert result.threshold > 0

        # Sensitivity analysis on the same data
        df = sensitivity_analysis(
            y,
            p,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=[1000, 5000, 10000],
            cost_fp=50,
        )
        assert len(df) == 3
        assert "optimal_threshold" in df.columns
        # Higher FN cost should generally push threshold lower (flag more)
        # (not guaranteed with tiny data, but the function should run cleanly)
