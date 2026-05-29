# tests/test_preprocess.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Unit tests for preprocessing functions
#
# WHY WRITE TESTS?
# - Industry: companies require tests before merging code
# - Research: proves your pipeline produces correct outputs
# - GitHub: shows professional software engineering practices
#
# HOW TO RUN:
#   pytest tests/test_preprocess.py -v
# ─────────────────────────────────────────────────────────────

import sys, os
import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import (normalize, create_sequences,
                             split_data, clean_data, aggregate_weekly)


# ── Fixtures: reusable test data ─────────────────────────────

@pytest.fixture
def sample_df():
    """Creates a minimal fake retail DataFrame for testing."""
    return pd.DataFrame({
        "InvoiceNo":   ["1001", "1002", "C1003", "1004", "1005"],
        "Quantity":    [5,       10,     -2,       0,      8],
        "UnitPrice":   [2.5,     5.0,    1.0,      3.0,    0.0],
        "CustomerID":  [12345,   67890,  11111,    np.nan, 22222],
        "Country":     ["United Kingdom"] * 5,
        "InvoiceDate": pd.date_range("2011-01-01", periods=5, freq="D"),
        "Revenue":     [12.5,    50.0,   -2.0,     0.0,    0.0],
    })

@pytest.fixture
def sample_series():
    """Creates a simple weekly time series for sequence tests."""
    dates = pd.date_range("2010-01-01", periods=52, freq="W")
    values = np.random.uniform(50000, 200000, size=52)
    return pd.Series(values, index=dates)


# ── Test: cleaning removes bad rows ──────────────────────────

def test_clean_removes_cancelled(sample_df):
    """Rows with InvoiceNo starting with C must be removed."""
    cleaned = clean_data(sample_df)
    # InvoiceNo "C1003" should be gone
    assert not any(cleaned["InvoiceNo"].str.startswith("C"))

def test_clean_removes_missing_customer(sample_df):
    """Rows with missing CustomerID must be removed."""
    cleaned = clean_data(sample_df)
    assert cleaned["CustomerID"].isna().sum() == 0

def test_clean_removes_zero_quantity(sample_df):
    """Rows with Quantity <= 0 must be removed."""
    cleaned = clean_data(sample_df)
    assert (cleaned["Quantity"] <= 0).sum() == 0


# ── Test: normalization ──────────────────────────────────────

def test_normalize_range():
    """Scaled values must all be in [0, 1]."""
    series = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0])
    scaled, scaler = normalize(series)
    assert scaled.min() >= 0.0
    assert scaled.max() <= 1.0

def test_normalize_inverse():
    """Inverse transform must recover original values."""
    series = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0])
    scaled, scaler = normalize(series)
    recovered = scaler.inverse_transform(scaled.reshape(-1, 1)).flatten()
    np.testing.assert_array_almost_equal(series.values, recovered, decimal=4)


# ── Test: sequence creation ──────────────────────────────────

def test_sequence_shapes():
    """X must be 3D, y must be 1D, lengths must match."""
    data = np.linspace(0, 1, 100)
    seq_len = 12
    X, y = create_sequences(data, seq_length=seq_len)

    # X should be (n_samples, seq_length, 1)
    assert X.ndim == 3
    assert X.shape[1] == seq_len
    assert X.shape[2] == 1

    # y should be 1D
    assert y.ndim == 1

    # Number of samples = total - seq_length
    assert len(X) == len(data) - seq_len
    assert len(y) == len(X)

def test_sequence_values():
    """Each y value must equal the element immediately after its X window."""
    data = np.arange(20, dtype=float)
    X, y = create_sequences(data, seq_length=3)
    # First sequence: X=[0,1,2], y=3
    assert X[0].flatten().tolist() == [0.0, 1.0, 2.0]
    assert y[0] == 3.0


# ── Test: train/test split ───────────────────────────────────

def test_split_sizes():
    """Train + test must equal total samples; no data lost."""
    data = np.random.rand(50, 12, 1)
    labels = np.random.rand(50)
    X_train, X_test, y_train, y_test = split_data(data, labels, test_split=0.2)

    assert len(X_train) + len(X_test) == 50
    assert len(y_train) + len(y_test) == 50

def test_split_no_shuffle():
    """Split must be chronological — last rows go to test set."""
    data = np.arange(100).reshape(100, 1, 1).astype(float)
    labels = np.arange(100, dtype=float)
    X_train, X_test, y_train, y_test = split_data(data, labels, test_split=0.2)

    # Last element of train must come before first element of test
    assert X_train[-1][0][0] < X_test[0][0][0]
