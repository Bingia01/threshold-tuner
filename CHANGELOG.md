# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2025-02-27

### Added

- `ThresholdTuner` class with `tune()` and `tune_cv()` methods
- Cost-aware objectives: `cost_objective`, `intervention_cost_objective`
- Metric-based objective: `metric_objective` (f1, precision, recall)
- `CalibratedScorer` for isotonic probability calibration
- `sensitivity_analysis()` for parameter sweeps
- Plotting: `plot_cost_curve`, `plot_threshold_comparison`, `plot_sensitivity`
- Input validation for all public APIs
- Full type hints with `py.typed` marker
- GitHub Actions CI (Python 3.9 -- 3.12)
