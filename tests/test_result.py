"""Tests for ThresholdResult dataclass."""

import numpy as np
import pytest

from threshold_tuner.result import ThresholdResult


@pytest.fixture
def sample_result():
    """A minimal valid ThresholdResult."""
    return ThresholdResult(
        threshold=0.35,
        objective_value=-150.0,
        objective_name="cost",
        confusion={"tp": 80, "fp": 20, "tn": 80, "fn": 20},
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8, "auc": 0.9},
        all_thresholds=np.arange(0.01, 1.0, 0.01),
        all_scores=np.random.RandomState(42).randn(99),
    )


def test_result_is_frozen(sample_result):
    """ThresholdResult should be immutable."""
    with pytest.raises(AttributeError):
        sample_result.threshold = 0.5


def test_summary_returns_string(sample_result):
    """summary() should return a multi-line string with key info."""
    s = sample_result.summary()
    assert isinstance(s, str)
    assert "0.3500" in s  # threshold
    assert "cost" in s  # objective name
    assert "TP=80" in s  # confusion values


def test_to_dict_roundtrip(sample_result):
    """to_dict() output should contain all fields and be JSON-safe."""
    d = sample_result.to_dict()

    assert d["threshold"] == 0.35
    assert d["objective_name"] == "cost"
    assert d["confusion"]["tp"] == 80
    assert d["metrics"]["auc"] == 0.9
    assert isinstance(d["all_thresholds"], list)
    assert isinstance(d["all_scores"], list)


def test_repr_is_readable(sample_result):
    """repr should show threshold, objective, and metrics."""
    r = repr(sample_result)
    assert "ThresholdResult" in r
    assert "0.3500" in r
    assert "cost" in r
