# src/train.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Main entry point — runs the complete pipeline:
#          preprocess → train → evaluate → visualize
#
# HOW TO RUN:
#   python src/train.py
# ─────────────────────────────────────────────────────────────

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import run_preprocessing
from src.model      import RetailLSTM
from src.evaluate   import evaluate, baseline_persistence
from src.visualize  import (plot_weekly_sales, plot_predictions,
                             plot_training_loss, plot_error_distribution)
from config         import SEQUENCE_LENGTH
import pandas as pd


def main():
    print("\n" + "="*50)
    print("  LSTM RETAIL SALES FORECASTING PIPELINE")
    print("="*50 + "\n")

    # ── Step 1: Preprocess ───────────────────────────────────
    # Returns:
    #   X_train, X_test  — input sequences (scaled, 3D)
    #   y_train, y_test  — target values   (scaled, 1D)
    #   scaler           — fitted MinMaxScaler (for inverse transform)
    #   weekly           — original weekly series (for plotting)
    X_train, X_test, y_train, y_test, scaler, weekly = run_preprocessing()

    # ── Step 2: Plot raw data ────────────────────────────────
    plot_weekly_sales(weekly)

    # ── Step 3: Build and train model ────────────────────────
    # RetailLSTM() builds the architecture inside __init__
    model = RetailLSTM()

    # Pass 10% of training data as validation set (inside train())
    history = model.train(X_train, y_train)

    # ── Step 4: Plot training curves ─────────────────────────
    plot_training_loss(history)

    # ── Step 5: Generate predictions ─────────────────────────
    y_pred_scaled = model.predict(X_test)

    # ── Step 6: Evaluate LSTM ────────────────────────────────
    # evaluate() inverse-scales and computes RMSE, MAE, MAPE
    lstm_metrics, y_true_real, y_pred_real = evaluate(
        y_test, y_pred_scaled, scaler, label="LSTM"
    )

    # ── Step 7: Evaluate baseline (for comparison) ───────────
    # A good model must beat the naive "predict last week" baseline
    baseline_metrics, _, _ = baseline_persistence(y_test, scaler)

    # ── Step 8: Print comparison ─────────────────────────────
    print("\n📊 MODEL COMPARISON")
    print(f"  {'Metric':<10} {'Baseline':>15} {'LSTM':>15} {'Improvement':>15}")
    print("-" * 58)
    for metric in ["RMSE", "MAE", "MAPE_%"]:
        b = baseline_metrics[metric]
        l = lstm_metrics[metric]
        improvement = ((b - l) / b) * 100
        print(f"  {metric:<10} {b:>15,.1f} {l:>15,.1f} {improvement:>14.1f}%")

    # ── Step 9: Visualise predictions ────────────────────────
    plot_predictions(y_true_real, y_pred_real, weekly, SEQUENCE_LENGTH)
    plot_error_distribution(y_true_real, y_pred_real)

    print("\n✅ Pipeline complete. Check the results/ folder for plots and metrics.")


if __name__ == "__main__":
    main()
