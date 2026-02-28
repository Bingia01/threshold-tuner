"""
Shared test fixtures for threshold-tuner tests.

All fixtures use a fixed random seed for reproducibility.
"""

import numpy as np
import pytest


@pytest.fixture
def y_true_balanced():
    """50/50 balanced binary labels (200 samples)."""
    return np.array([0] * 100 + [1] * 100)


@pytest.fixture
def y_true_imbalanced():
    """90/10 imbalanced binary labels (1000 samples)."""
    return np.array([0] * 900 + [1] * 100)


@pytest.fixture
def y_proba_good(y_true_balanced):
    """Probabilities that separate classes well (AUC ~0.95+).

    Positives get probabilities centered around 0.8,
    negatives around 0.2, with some overlap.
    """
    rng = np.random.RandomState(42)
    n = len(y_true_balanced)
    proba = np.zeros(n)

    # Negatives: centered at 0.2
    neg_mask = y_true_balanced == 0
    proba[neg_mask] = rng.beta(2, 8, size=neg_mask.sum())

    # Positives: centered at 0.8
    pos_mask = y_true_balanced == 1
    proba[pos_mask] = rng.beta(8, 2, size=pos_mask.sum())

    return np.clip(proba, 0.001, 0.999)


@pytest.fixture
def y_proba_random(y_true_balanced):
    """Random probabilities (AUC ~0.5 — no signal)."""
    rng = np.random.RandomState(99)
    return rng.uniform(0.0, 1.0, size=len(y_true_balanced))


@pytest.fixture
def y_proba_imbalanced_good(y_true_imbalanced):
    """Good probabilities for the imbalanced dataset."""
    rng = np.random.RandomState(42)
    n = len(y_true_imbalanced)
    proba = np.zeros(n)

    neg_mask = y_true_imbalanced == 0
    proba[neg_mask] = rng.beta(2, 8, size=neg_mask.sum())

    pos_mask = y_true_imbalanced == 1
    proba[pos_mask] = rng.beta(6, 3, size=pos_mask.sum())

    return np.clip(proba, 0.001, 0.999)
