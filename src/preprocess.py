# src/preprocess.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Load raw UCI retail data → clean it → aggregate to
#          weekly sales → normalize → create LSTM sequences
#
# WHY EACH STEP EXISTS is explained line by line below
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.preprocessing import MinMaxScaler
from config import (DATA_RAW, DATA_PROCESSED, COUNTRY,
                    FREQ, SEQUENCE_LENGTH, TEST_SPLIT, RANDOM_SEED)

np.random.seed(RANDOM_SEED)


# ════════════════════════════════════════════════════════════
# STEP 1 — LOAD RAW DATA
# ════════════════════════════════════════════════════════════

def load_raw_data(filepath=DATA_RAW):
    """
    Loads the Excel file into a Pandas DataFrame.

    WHY EXCEL? The UCI dataset comes as .xlsx — real-world
    data rarely arrives as a clean CSV. This is realistic.
    """
    print("Loading raw data...")

    # read_excel reads .xlsx files into a DataFrame
    # dtype=str for InvoiceNo prevents auto-conversion of numbers
    df = pd.read_excel(filepath, dtype={"InvoiceNo": str})

    print(f"  Raw shape: {df.shape}")           # (rows, columns)
    print(f"  Columns:   {list(df.columns)}")
    return df


# ════════════════════════════════════════════════════════════
# STEP 2 — CLEAN THE DATA
# ════════════════════════════════════════════════════════════

def clean_data(df, country=COUNTRY):
    """
    Removes bad rows and filters to one country.

    WHY FILTER TO UK?
    - 91% of records are from UK → enough data for a robust model
    - Mixing countries adds currency/seasonality noise
    - Industry practice: build one model per major market

    LINE BY LINE:
    """

    # Drop rows where CustomerID is missing
    # WHY: Transactions without a customer have no business context
    #      and inflate totals with one-off or anonymous purchases
    df = df.dropna(subset=["CustomerID"])

    # Remove cancelled orders — they start with "C" in InvoiceNo
    # WHY: A cancellation is a negative event, not a sale.
    #      Including them would distort revenue totals downward
    df = df[~df["InvoiceNo"].str.startswith("C")]

    # Keep only rows where Quantity > 0
    # WHY: Data entry errors sometimes leave zero or negative quantities
    df = df[df["Quantity"] > 0]

    # Keep only rows where UnitPrice > 0
    # WHY: Free/promotional items should not count as revenue
    df = df[df["UnitPrice"] > 0]

    # Filter to the chosen country
    # WHY: Isolate one market for a cleaner, more interpretable model
    df = df[df["Country"] == country].copy()

    # Parse InvoiceDate as a proper datetime object
    # WHY: Raw data has dates as strings — we need datetime for
    #      time-based operations like resampling and sorting
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Create Revenue column = Quantity × UnitPrice
    # WHY: We are forecasting total revenue, not unit count.
    #      This is the most common retail KPI.
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    print(f"  After cleaning: {df.shape}")
    return df


# ════════════════════════════════════════════════════════════
# STEP 3 — AGGREGATE TO WEEKLY SALES
# ════════════════════════════════════════════════════════════

def aggregate_weekly(df, freq=FREQ):
    """
    Collapses 541K rows into one revenue value per week.

    WHY WEEKLY and not daily?
    - Daily data is very noisy (weekends, bank holidays)
    - Weekly aggregation smooths noise and captures real trends
    - 12 weeks of lookback gives the model 3 months of context
    - This is standard in retail demand forecasting literature
    """

    # Set InvoiceDate as the DataFrame index
    # WHY: Pandas resample() requires a DatetimeIndex
    df = df.set_index("InvoiceDate")

    # Resample: group all transactions that fall in the same week
    # and sum their Revenue values
    # "W" = weekly frequency, aligned to Sunday
    # WHY resample not groupby? resample handles time gaps
    # automatically (fills missing weeks with NaN)
    weekly = df["Revenue"].resample(freq).sum()

    # Forward-fill any missing weeks
    # WHY: Some weeks may have zero transactions (bank holidays)
    # We fill forward rather than leaving NaN, which breaks LSTM
    weekly = weekly.fillna(method="ffill")

    # Drop any remaining NaN at the start before data begins
    weekly = weekly.dropna()

    print(f"  Weekly series length: {len(weekly)} weeks")
    print(f"  Date range: {weekly.index[0]} → {weekly.index[-1]}")
    return weekly


# ════════════════════════════════════════════════════════════
# STEP 4 — NORMALIZE THE DATA
# ════════════════════════════════════════════════════════════

def normalize(series):
    """
    Scales all values to the range [0, 1].

    WHY NORMALIZE?
    - LSTM uses sigmoid/tanh activations that work best in [0,1] range
    - Raw revenue values (50,000 – 900,000) would cause vanishing/
      exploding gradients during backpropagation
    - We must INVERSE this scaling later to get real £ predictions

    WHY MinMaxScaler not StandardScaler?
    - MinMax preserves the shape of the original distribution
    - StandardScaler assumes Gaussian distribution — retail sales
      have heavy tails and are not Gaussian
    """

    # Reshape to 2D: scaler expects shape (n_samples, n_features)
    # .values converts pandas Series to numpy array
    values = series.values.reshape(-1, 1)

    # Create the scaler object
    scaler = MinMaxScaler(feature_range=(0, 1))

    # fit_transform: learns min/max from data, then scales it
    scaled = scaler.fit_transform(values)

    # Return scaled values (flat 1D array) AND the scaler object
    # WHY return scaler? We need it later to INVERSE transform
    # predictions back to real £ values
    return scaled.flatten(), scaler


# ════════════════════════════════════════════════════════════
# STEP 5 — CREATE SEQUENCES FOR LSTM
# ════════════════════════════════════════════════════════════

def create_sequences(scaled_values, seq_length=SEQUENCE_LENGTH):
    """
    Converts a 1D time series into (X, y) pairs for supervised learning.

    HOW IT WORKS:
    Given [w1, w2, w3, w4, w5, w6] with seq_length=3:
      X[0] = [w1, w2, w3],  y[0] = w4   ← predict week 4 from weeks 1-3
      X[1] = [w2, w3, w4],  y[1] = w5   ← predict week 5 from weeks 2-4
      X[2] = [w3, w4, w5],  y[2] = w6   ← predict week 6 from weeks 3-5

    This sliding window approach gives the LSTM context of the
    past `seq_length` weeks to predict the next week.

    SHAPE OUTPUT:
    X shape: (n_samples, seq_length, 1)  ← LSTM needs 3D input
    y shape: (n_samples,)
    """
    X, y = [], []

    # Slide a window of size seq_length across the series
    for i in range(len(scaled_values) - seq_length):
        # Take seq_length consecutive values as input
        X.append(scaled_values[i : i + seq_length])
        # The very next value is the target to predict
        y.append(scaled_values[i + seq_length])

    X = np.array(X)
    y = np.array(y)

    # Reshape X to 3D: (samples, timesteps, features)
    # WHY 3D? LSTM layers in Keras require this exact shape
    # features=1 because we have one variable (revenue)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    print(f"  X shape: {X.shape}  (samples, timesteps, features)")
    print(f"  y shape: {y.shape}")
    return X, y


# ════════════════════════════════════════════════════════════
# STEP 6 — TRAIN / TEST SPLIT
# ════════════════════════════════════════════════════════════

def split_data(X, y, test_split=TEST_SPLIT):
    """
    Splits sequences into training and test sets.

    WHY NOT SHUFFLE?
    This is time series data. Shuffling would let future data
    leak into training, making results look artificially good.
    We always split chronologically — train on past, test on future.
    """

    # Calculate how many samples go into the test set
    split_idx = int(len(X) * (1 - test_split))

    # First split_idx samples → training
    X_train, y_train = X[:split_idx], y[:split_idx]

    # Remaining samples → testing (chronologically later)
    X_test,  y_test  = X[split_idx:], y[split_idx:]

    print(f"  Train samples: {len(X_train)}")
    print(f"  Test samples:  {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ════════════════════════════════════════════════════════════
# MAIN PIPELINE — runs all steps in order
# ════════════════════════════════════════════════════════════

def run_preprocessing():
    """
    End-to-end preprocessing pipeline.
    Returns everything needed for model training.
    """
    print("\n=== PREPROCESSING PIPELINE ===")

    df      = load_raw_data()
    df      = clean_data(df)
    weekly  = aggregate_weekly(df)

    # Save processed weekly series for reproducibility / audit trail
    os.makedirs(os.path.dirname(DATA_PROCESSED), exist_ok=True)
    weekly.to_csv(DATA_PROCESSED)
    print(f"  Saved processed data to: {DATA_PROCESSED}")

    scaled, scaler = normalize(weekly)
    X, y           = create_sequences(scaled)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("=== PREPROCESSING COMPLETE ===\n")
    return X_train, X_test, y_train, y_test, scaler, weekly


if __name__ == "__main__":
    run_preprocessing()
