# src/visualize.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Generate all plots for analysis and reporting
# Saves to results/ folder as publication-quality PNG files
# ─────────────────────────────────────────────────────────────

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR

# Use a clean style suitable for research papers
plt.style.use("seaborn-v0_8-whitegrid")

# Standard figure size for papers (matches most journal templates)
FIG_W, FIG_H = 12, 5


def save(filename):
    """Helper to save figure to results/ directory."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    # dpi=150: high resolution for papers/presentations
    # bbox_inches="tight": no clipping of axis labels
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def plot_weekly_sales(weekly_series):
    """
    Plot 1: Raw weekly sales time series.
    Shows the full dataset before any modelling.
    Helps identify trends, seasonality, and outliers visually.
    """
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    ax.plot(weekly_series.index, weekly_series.values,
            color="#2563EB", linewidth=1.5, label="Weekly Revenue")

    # Shade the area under the curve — common in financial charts
    ax.fill_between(weekly_series.index, weekly_series.values,
                    alpha=0.1, color="#2563EB")

    ax.set_title("Weekly Retail Sales Revenue — UCI Online Retail Dataset",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Revenue (£)", fontsize=11)

    # Format x-axis as Month-Year (e.g. Jan 2011)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    ax.legend()

    save("01_weekly_sales.png")


def plot_predictions(y_true, y_pred, weekly_series, seq_length):
    """
    Plot 2: Actual vs Predicted sales.
    This is the core result plot — shows how well the model forecasts.

    WHY align dates?
    The first seq_length weeks are used as the first input window,
    so predictions start from week seq_length+1 of the original series.
    """
    # Get the date index for the test period
    # The test set starts at 80% of the series
    split = int(len(weekly_series) * 0.8)
    test_dates = weekly_series.index[split + seq_length:]

    # Trim to match lengths (safety check)
    n = min(len(test_dates), len(y_true), len(y_pred))
    test_dates = test_dates[:n]
    y_true     = y_true[:n]
    y_pred     = y_pred[:n]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    ax.plot(test_dates, y_true, color="#2563EB",
            linewidth=2, label="Actual Revenue", marker="o", markersize=4)
    ax.plot(test_dates, y_pred, color="#DC2626",
            linewidth=2, label="LSTM Forecast",  marker="s", markersize=4,
            linestyle="--")

    ax.set_title("LSTM Forecast vs Actual Weekly Revenue",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Revenue (£)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)
    ax.legend(fontsize=11)

    save("02_predictions_vs_actual.png")


def plot_training_loss(history):
    """
    Plot 3: Training and validation loss curves.

    WHY PLOT LOSS?
    - Research: confirms the model converged and did not overfit
    - If val_loss rises while train_loss falls → overfitting
    - If both losses plateau early → underfitting or LR too low
    This plot appears in almost every ML research paper.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(history.history["loss"],     label="Train Loss", color="#2563EB")
    ax.plot(history.history["val_loss"], label="Val Loss",   color="#DC2626",
            linestyle="--")

    # Mark where early stopping kicked in
    best_epoch = np.argmin(history.history["val_loss"])
    ax.axvline(x=best_epoch, color="gray", linestyle=":", linewidth=1.5,
               label=f"Best epoch ({best_epoch})")

    ax.set_title("Training vs Validation Loss (MSE)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch",   fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.legend()

    save("03_training_loss.png")


def plot_error_distribution(y_true, y_pred):
    """
    Plot 4: Distribution of prediction errors (residuals).

    WHY RESIDUAL ANALYSIS?
    - Research requirement: errors should be normally distributed
      around zero (white noise) for a well-calibrated model
    - Systematic bias (mean ≠ 0) means the model consistently
      over- or under-predicts — a sign of a structural problem
    - Used in Ljung-Box tests and other diagnostic checks in papers
    """
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: histogram of residuals
    axes[0].hist(residuals, bins=20, color="#2563EB", edgecolor="white", alpha=0.8)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero error")
    axes[0].set_title("Residual Distribution",   fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Prediction Error (£)",   fontsize=11)
    axes[0].set_ylabel("Frequency",              fontsize=11)
    axes[0].legend()

    # Right: scatter plot (actual vs predicted)
    axes[1].scatter(y_true, y_pred, alpha=0.6, color="#2563EB", s=40)
    # Perfect prediction line (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val],
                 "r--", linewidth=1.5, label="Perfect forecast")
    axes[1].set_title("Actual vs Predicted (Scatter)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Actual Revenue (£)",  fontsize=11)
    axes[1].set_ylabel("Predicted Revenue (£)", fontsize=11)
    axes[1].legend()

    plt.tight_layout()
    save("04_error_analysis.png")
