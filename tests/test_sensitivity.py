"""Tests for sensitivity_analysis function."""

import pandas as pd

from threshold_tuner.objectives import cost_objective, intervention_cost_objective
from threshold_tuner.sensitivity import sensitivity_analysis


class TestSensitivityAnalysis:
    """Tests for parameter sweep sensitivity analysis."""

    def test_returns_dataframe(self, y_true_balanced, y_proba_good):
        """sensitivity_analysis should return a DataFrame."""
        df = sensitivity_analysis(
            y_true_balanced,
            y_proba_good,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=[100, 500, 1000],
            cost_fp=10,
        )
        assert isinstance(df, pd.DataFrame)

    def test_correct_number_of_rows(self, y_true_balanced, y_proba_good):
        """Should have one row per parameter value."""
        values = [100, 500, 1000, 5000]
        df = sensitivity_analysis(
            y_true_balanced,
            y_proba_good,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=values,
            cost_fp=10,
        )
        assert len(df) == len(values)

    def test_expected_columns(self, y_true_balanced, y_proba_good):
        """DataFrame should have all expected columns."""
        df = sensitivity_analysis(
            y_true_balanced,
            y_proba_good,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=[100, 1000],
            cost_fp=10,
        )
        expected_cols = {
            "param_value",
            "optimal_threshold",
            "objective_value",
            "precision",
            "recall",
            "f1",
            "tp",
            "fp",
            "tn",
            "fn",
        }
        assert expected_cols.issubset(set(df.columns))

    def test_threshold_changes_with_cost_ratio(self, y_true_balanced, y_proba_good):
        """As cost_fn increases, the optimal threshold should generally decrease
        (we want to catch more positives when missing them is expensive)."""
        df = sensitivity_analysis(
            y_true_balanced,
            y_proba_good,
            objective=cost_objective,
            param_name="cost_fn",
            param_values=[10, 100, 1000, 10000],
            cost_fp=10,
        )
        # Threshold at highest cost_fn should be <= threshold at lowest
        assert df.iloc[-1]["optimal_threshold"] <= df.iloc[0]["optimal_threshold"]

    def test_works_with_intervention_objective(self, y_true_balanced, y_proba_good):
        """Should work with intervention_cost_objective too."""
        df = sensitivity_analysis(
            y_true_balanced,
            y_proba_good,
            objective=intervention_cost_objective,
            param_name="effectiveness",
            param_values=[0.1, 0.3, 0.5, 0.7],
            call_cost=5,
            noshow_cost=250,
        )
        assert len(df) == 4
        # Higher effectiveness should generally yield better (less negative) objective
        assert df.iloc[-1]["objective_value"] >= df.iloc[0]["objective_value"]
