# threshold-tuner

[![Tests](https://github.com/Bingia01/threshold-tuner/actions/workflows/tests.yml/badge.svg)](https://github.com/Bingia01/threshold-tuner/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Cost-aware threshold optimization for binary classifiers.

## Why?

Most binary classifiers default to a 0.5 threshold. This is almost never optimal in the real world, where the cost of a false negative (missing a fraud case, a medical condition, a customer churn) is very different from a false positive (an unnecessary follow-up call, a redundant test).

`threshold-tuner` finds the threshold that minimizes your actual business cost — not just the one that maximizes F1.

## Installation

```bash
pip install threshold-tuner
```

Or install from source:

```bash
git clone https://github.com/Bingia01/threshold-tuner.git
cd threshold-tuner
pip install -e ".[dev]"
```

## Quick Start

### 1. F1-Optimal Threshold (5 lines)

```python
from threshold_tuner import ThresholdTuner

tuner = ThresholdTuner("f1")
result = tuner.tune(y_true, y_proba)
print(result.summary())
```

### 2. Cost-Sensitive Threshold

When false negatives cost more than false positives:

```python
from threshold_tuner import ThresholdTuner

# Missing a real claim costs $5,000; investigating a false alarm costs $50
tuner = ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
result = tuner.tune(y_true, y_proba)

print(f"Optimal threshold: {result.threshold:.3f}")
print(f"Precision: {result.metrics['precision']:.3f}")
print(f"Recall: {result.metrics['recall']:.3f}")
```

### 3. Intervention Cost Model

For scenarios where flagging a case triggers an action (phone call, email, inspection) that prevents some fraction of losses:

```python
from threshold_tuner import ThresholdTuner

tuner = ThresholdTuner(
    "intervention_cost",
    call_cost=5.0,        # cost per reminder call
    noshow_cost=250.0,    # revenue lost per missed appointment
    effectiveness=0.30,   # 30% of called patients actually show up
)
result = tuner.tune(y_true, y_proba)
print(result.summary())
```

### 4. Cross-Validated Threshold Tuning

Avoid overfitting the threshold to a single validation split:

```python
from threshold_tuner import ThresholdTuner
from sklearn.ensemble import GradientBoostingClassifier

tuner = ThresholdTuner("f1")
result = tuner.tune_cv(X, y, GradientBoostingClassifier(), cv=5, random_state=42)
print(f"CV-optimized threshold: {result.threshold:.3f}")
```

### 5. Sensitivity Analysis

See how robust your threshold is when business parameters change:

```python
from threshold_tuner import sensitivity_analysis, cost_objective

df = sensitivity_analysis(
    y_true, y_proba,
    objective=cost_objective,
    param_name="cost_fn",
    param_values=[1000, 2000, 5000, 10000],
    cost_fp=50,
)
print(df[["param_value", "optimal_threshold", "recall", "f1"]])
```

### 6. Probability Calibration

Calibrate probabilities before tuning for more reliable thresholds:

```python
from threshold_tuner import ThresholdTuner, CalibratedScorer

# Calibrate raw probabilities
calibrator = CalibratedScorer()
calibrated_proba = calibrator.fit_transform(y_val, raw_proba)

# Then tune on calibrated probabilities
tuner = ThresholdTuner("cost", cost_fn=5000, cost_fp=50)
result = tuner.tune(y_val, calibrated_proba)
```

### 7. Visualization

```python
from threshold_tuner import plot_cost_curve, plot_threshold_comparison

# Single objective curve
fig = plot_cost_curve(result)
fig.savefig("cost_curve.png", dpi=150, bbox_inches="tight")

# Compare multiple objectives
fig = plot_threshold_comparison({
    "F1": f1_result,
    "Business Cost": cost_result,
})
fig.savefig("comparison.png", dpi=150, bbox_inches="tight")
```

## API Reference

### `ThresholdTuner(objective, thresholds=None, **objective_kwargs)`

| Parameter | Type | Description |
|---|---|---|
| `objective` | `str` or `callable` | `"f1"`, `"cost"`, `"intervention_cost"`, `"precision"`, `"recall"`, or any custom function |
| `thresholds` | array-like | Thresholds to sweep. Default: 0.01 to 0.99 in steps of 0.01 |
| `**objective_kwargs` | keyword args | Passed to the objective function (e.g., `cost_fn=5000`) |

**Methods:**
- `tune(y_true, y_proba) -> ThresholdResult` — find the best threshold
- `tune_cv(X, y, estimator, cv=5, random_state=42) -> ThresholdResult` — cross-validated tuning

### `ThresholdResult`

| Attribute | Type | Description |
|---|---|---|
| `threshold` | `float` | Optimal threshold |
| `objective_value` | `float` | Objective score at optimal threshold |
| `confusion` | `dict` | `{"tp", "fp", "tn", "fn"}` |
| `metrics` | `dict` | `{"precision", "recall", "f1", "auc"}` |
| `all_thresholds` | `ndarray` | All evaluated thresholds |
| `all_scores` | `ndarray` | Objective score at each threshold |

**Methods:** `summary()`, `to_dict()`

### Built-in Objectives

| Function | Use Case | Key Parameters |
|---|---|---|
| `cost_objective` | Minimize FN + FP costs | `cost_fn`, `cost_fp` |
| `intervention_cost_objective` | Minimize cost with intervention effectiveness | `call_cost`, `noshow_cost`, `effectiveness` |
| `metric_objective` | Maximize a metric | `metric="f1"` / `"precision"` / `"recall"` |

### Custom Objectives

Any function with this signature works:

```python
def my_objective(y_true, y_proba, threshold, **kwargs) -> float:
    """Return a score where higher = better."""
    y_pred = (y_proba >= threshold).astype(int)
    # ... your logic here ...
    return score  # higher is better

tuner = ThresholdTuner(my_objective, my_param=42)
result = tuner.tune(y_true, y_proba)
```

If your function computes a cost (lower = better), return the negative so that `argmax` finds the minimum cost.

## FAQ

**Why not just use sklearn's `CalibratedClassifierCV`?**

`CalibratedClassifierCV` wraps the entire estimator and requires re-fitting it. `threshold-tuner`'s `CalibratedScorer` calibrates probabilities you already have — from any source (a deployed model, an ensemble average, a Kaggle submission).

**Should I calibrate before tuning?**

It depends. If your model's probabilities are well-calibrated already (check with a reliability diagram), calibration won't help much. If they're systematically off (e.g., a neural net that outputs over-confident scores), calibrating first gives the threshold optimizer better data to work with. Try both and compare.

**Does this work with multi-class problems?**

Not directly. `threshold-tuner` is designed for binary classification (positive vs. negative). For multi-class, you'd apply it to one class at a time in a one-vs-rest setup.

**How do I know if my threshold is robust?**

Use `sensitivity_analysis()`. It sweeps one business parameter at a time and shows you how the optimal threshold changes. If small changes in your cost estimates cause big threshold swings, your choice is fragile and you should gather better cost data.

## Contributing

Bug reports and pull requests are welcome on [GitHub](https://github.com/Bingia01/threshold-tuner).

To set up a development environment:

```bash
git clone https://github.com/Bingia01/threshold-tuner.git
cd threshold-tuner
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint and format
ruff check src/ tests/
ruff format src/ tests/

# Type check
mypy src/threshold_tuner/
```

## License

MIT
