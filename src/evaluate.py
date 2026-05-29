# src/evaluate.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Calculate and report model performance metrics
#
# THREE METRICS USED — each tells a different story:
#
# RMSE (Root Mean Squared Error)
#   - Same unit as target (£)
#   - Penalises large errors heavily (squares them)
#   - Industry standard for forecasting benchmarks
#
# MAE (Mean Absolute Error)
#   - Average absolute error in £
#   - More interpretable than RMSE
#   - Less sensitive to outliers
#
# MAPE (Mean Absolute Percentage Error)
#   - Error as a percentage of actual value
#   - Scale-independent → can compare across products/stores
#   - Research papers use this for cross-study comparison
#   - Weakness: undefined when actual = 0 (handle carefully)
# ─────────────────────────────────────────────────────────────

import numpy as np
import json, os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR


def rmse(y_true, y_pred):
    """
    Root Mean Squared Error in original £ scale.
    Formula: sqrt( mean( (actual - predicted)^2 ) )
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    """
    Mean Absolute Error in original £ scale.
    Formula: mean( |actual - predicted| )
    """
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true, y_pred, epsilon=1e-8):
    """
    Mean Absolute Percentage Error (%).
    Formula: mean( |actual - predicted| / actual ) × 100

    epsilon: tiny value added to denominator to avoid division by zero
    WHY epsilon? Some weeks may have near-zero revenue after cleaning
    """
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def inverse_scale(scaled_values, scaler):
    """
    Converts scaled [0,1] predictions back to real £ values.

    WHY NEEDED? We normalised data before training.
    Predictions are in [0,1] scale — meaningless to stakeholders.
    We must invert the MinMaxScaler to get £ values.
    """
    # scaler expects 2D input, so reshape then flatten back
    return scaler.inverse_transform(
        scaled_values.reshape(-1, 1)
    ).flatten()


def evaluate(y_true_scaled, y_pred_scaled, scaler, label="LSTM"):
    """
    Full evaluation: inverse-scales predictions, computes all metrics,
    prints results, and saves to JSON for reproducibility.

    Parameters
    ----------
    y_true_scaled : array — actual values in [0,1] scale
    y_pred_scaled : array — predicted values in [0,1] scale
    scaler        : fitted MinMaxScaler from preprocessing
    label         : string label for the model being evaluated
    """

    # Convert back to real £ before computing metrics
    # WHY? RMSE in [0,1] scale is meaningless to business stakeholders
    y_true = inverse_scale(y_true_scaled, scaler)
    y_pred = inverse_scale(y_pred_scaled, scaler)

    metrics = {
        "model":  label,
        "RMSE":   round(rmse(y_true, y_pred), 2),
        "MAE":    round(mae(y_true, y_pred),  2),
        "MAPE_%": round(mape(y_true, y_pred), 2),
    }

    print(f"\n{'='*40}")
    print(f"  Model : {label}")
    print(f"  RMSE  : £{metrics['RMSE']:,.0f}")
    print(f"  MAE   : £{metrics['MAE']:,.0f}")
    print(f"  MAPE  : {metrics['MAPE_%']:.1f}%")
    print(f"{'='*40}\n")

    # Save metrics to JSON — important for research reproducibility
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"metrics_{label.lower()}.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to: {out_path}")

    return metrics, y_true, y_pred


def baseline_persistence(y_true_scaled, scaler):
    """
    Naive baseline: predict next week = this week (no change).

    WHY INCLUDE A BASELINE?
    - Research papers require you to beat a naive model
    - If your LSTM doesn't beat persistence, it's not learning
    - Standard in time series forecasting literature

    Persistence prediction: y_pred[t] = y_true[t-1]
    """
    # Shift actual values by 1 to get persistence predictions
    y_pred_scaled = y_true_scaled[:-1]   # all but last
    y_true_scaled = y_true_scaled[1:]    # all but first

    return evaluate(y_true_scaled, y_pred_scaled, scaler, label="Baseline_Persistence")
