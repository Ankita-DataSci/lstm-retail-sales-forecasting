# config.py
# ─────────────────────────────────────────────────────────────
# Central configuration file for the LSTM Retail Forecast project
# Change hyperparameters here — no need to touch model code
# ─────────────────────────────────────────────────────────────

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW        = os.path.join(BASE_DIR, "data", "Online_Retail.xlsx")
DATA_PROCESSED  = os.path.join(BASE_DIR, "data", "processed", "weekly_sales.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "lstm_retail.keras")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

# ── Data settings ────────────────────────────────────────────
COUNTRY         = "United Kingdom"   # Filter to one country for focus
FREQ            = "W"                # Weekly aggregation ("D" for daily)

# ── Sequence settings ────────────────────────────────────────
SEQUENCE_LENGTH = 12    # Number of past weeks the model sees (lookback window)
FORECAST_HORIZON = 1    # How many weeks ahead to predict (1 = next week)
TEST_SPLIT      = 0.2   # 20% of data used for testing

# ── Model hyperparameters ────────────────────────────────────
LSTM_UNITS_1    = 128   # Units in first LSTM layer
LSTM_UNITS_2    = 64    # Units in second LSTM layer
DENSE_UNITS     = 32    # Units in Dense layer before output
DROPOUT_RATE    = 0.2   # Dropout fraction (prevents overfitting)

# ── Training settings ────────────────────────────────────────
EPOCHS          = 50    # Max training epochs
BATCH_SIZE      = 16    # Samples per gradient update
LEARNING_RATE   = 0.001 # Adam optimizer learning rate
PATIENCE        = 10    # Early stopping patience (stops if no improvement)

# ── Reproducibility ──────────────────────────────────────────
RANDOM_SEED     = 42
