"""Tests for CalibratedScorer."""

import numpy as np
import pytest

from threshold_tuner.calibration import CalibratedScorer


class TestCalibratedScorer:
    """Tests for isotonic calibration wrapper."""

    def test_fit_transform_returns_array(self, y_true_balanced, y_proba_good):
        """fit_transform should return an array of the same length."""
        cal = CalibratedScorer()
        calibrated = cal.fit_transform(y_true_balanced, y_proba_good)
        assert isinstance(calibrated, np.ndarray)
        assert len(calibrated) == len(y_proba_good)

    def test_calibrated_probas_in_range(self, y_true_balanced, y_proba_good):
        """Calibrated probabilities should be in [0, 1]."""
        cal = CalibratedScorer()
        calibrated = cal.fit_transform(y_true_balanced, y_proba_good)
        assert calibrated.min() >= 0.0
        assert calibrated.max() <= 1.0

    def test_calibration_improves_alignment(self, y_true_balanced, y_proba_good):
        """After calibration, predicted probabilities should be closer to true rates.

        We check this by looking at the average predicted probability for
        each class — it should roughly match the class rate.
        """
        cal = CalibratedScorer()
        calibrated = cal.fit_transform(y_true_balanced, y_proba_good)

        # Average calibrated probability for actual positives should be > 0.5
        pos_mask = y_true_balanced == 1
        avg_pos = calibrated[pos_mask].mean()
        assert avg_pos > 0.5, f"Average calibrated proba for positives: {avg_pos:.3f}"

        # Average for actual negatives should be < 0.5
        neg_mask = y_true_balanced == 0
        avg_neg = calibrated[neg_mask].mean()
        assert avg_neg < 0.5, f"Average calibrated proba for negatives: {avg_neg:.3f}"

    def test_transform_without_fit_raises(self):
        """transform() before fit() should raise RuntimeError."""
        cal = CalibratedScorer()
        with pytest.raises(RuntimeError, match="fit"):
            cal.transform(np.array([0.5, 0.6]))

    def test_separate_fit_then_transform(self, y_true_balanced, y_proba_good):
        """fit() then transform() should work the same as fit_transform()."""
        cal1 = CalibratedScorer()
        combined = cal1.fit_transform(y_true_balanced, y_proba_good)

        cal2 = CalibratedScorer()
        cal2.fit(y_true_balanced, y_proba_good)
        separate = cal2.transform(y_proba_good)

        np.testing.assert_array_almost_equal(combined, separate)

    def test_monotonic_output(self, y_true_balanced):
        """Calibrated output should be monotonically non-decreasing with input.

        This is a key property of isotonic regression.
        """
        # Create a sorted input
        y_proba_sorted = np.linspace(0.0, 1.0, len(y_true_balanced))

        cal = CalibratedScorer()
        cal.fit(y_true_balanced, y_proba_sorted)
        calibrated = cal.transform(y_proba_sorted)

        # Check monotonicity: each value >= the previous one
        diffs = np.diff(calibrated)
        assert np.all(diffs >= -1e-10), "Calibrated output should be monotonic"
