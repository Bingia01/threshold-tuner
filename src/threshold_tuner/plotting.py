"""
Plotting utilities for threshold tuning results.

All functions return a matplotlib Figure so the caller can save, show,
or embed it however they want.

Usage:
    fig = plot_cost_curve(result)
    fig.savefig("cost_curve.png", dpi=150, bbox_inches="tight")
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from threshold_tuner.result import ThresholdResult


def plot_cost_curve(
    result: ThresholdResult,
    figsize: tuple[int, int] = (10, 6),
) -> Figure:
    """Plot the objective value across all thresholds with the optimum marked.

    Parameters
    ----------
    result : ThresholdResult
        Output from ThresholdTuner.tune().
    figsize : tuple, optional
        Figure size in inches. Default (10, 6).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        result.all_thresholds,
        result.all_scores,
        color="#2563eb",
        linewidth=2,
        label=f"{result.objective_name} score",
    )

    # Mark the optimal point
    ax.axvline(
        result.threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label=f"Optimal: {result.threshold:.3f}",
    )
    ax.scatter(
        [result.threshold],
        [result.objective_value],
        color="#dc2626",
        s=100,
        zorder=5,
    )

    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel(f"Objective ({result.objective_name})", fontsize=12)
    ax.set_title("Threshold Optimization", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return fig


def plot_threshold_comparison(
    results_dict: dict[str, ThresholdResult],
    figsize: tuple[int, int] = (10, 6),
) -> Figure:
    """Overlay multiple ThresholdResults to compare different objectives.

    Parameters
    ----------
    results_dict : dict of {str: ThresholdResult}
        Keys are labels (e.g. "F1", "Cost"), values are ThresholdResults.
        Each result's scores are independently normalized to [0, 1] so
        they can be compared on the same y-axis.
    figsize : tuple, optional
        Figure size. Default (10, 6).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    for i, (label, result) in enumerate(results_dict.items()):
        color = colors[i % len(colors)]
        scores = result.all_scores

        # Normalize to [0, 1] so different objectives are visually comparable
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min > 1e-10:
            scores_norm = (scores - s_min) / (s_max - s_min)
        else:
            scores_norm = np.ones_like(scores) * 0.5

        ax.plot(
            result.all_thresholds,
            scores_norm,
            color=color,
            linewidth=2,
            label=f"{label} (opt={result.threshold:.3f})",
        )
        ax.axvline(
            result.threshold,
            color=color,
            linestyle="--",
            linewidth=1,
            alpha=0.5,
        )

    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel("Normalized Score", fontsize=12)
    ax.set_title("Threshold Comparison Across Objectives", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return fig


def plot_sensitivity(
    sensitivity_df: pd.DataFrame,
    param_name: str,
    figsize: tuple[int, int] = (12, 5),
) -> Figure:
    """Plot how the optimal threshold and key metrics change with a parameter.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        Output from sensitivity_analysis(). Must have columns:
        param_value, optimal_threshold, precision, recall, f1.
    param_name : str
        Name of the swept parameter (used as the x-axis label).
    figsize : tuple, optional
        Figure size. Default (12, 5).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    x = sensitivity_df["param_value"]

    # Left panel: optimal threshold vs parameter
    axes[0].plot(x, sensitivity_df["optimal_threshold"], "o-", color="#2563eb", linewidth=2)
    axes[0].set_xlabel(param_name, fontsize=12)
    axes[0].set_ylabel("Optimal Threshold", fontsize=12)
    axes[0].set_title("Optimal Threshold vs Parameter", fontsize=13, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Right panel: precision, recall, F1 vs parameter
    axes[1].plot(x, sensitivity_df["precision"], "s--", color="#dc2626", label="Precision")
    axes[1].plot(x, sensitivity_df["recall"], "^--", color="#16a34a", label="Recall")
    axes[1].plot(x, sensitivity_df["f1"], "o-", color="#2563eb", linewidth=2, label="F1")
    axes[1].set_xlabel(param_name, fontsize=12)
    axes[1].set_ylabel("Metric Value", fontsize=12)
    axes[1].set_title("Metrics vs Parameter", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
