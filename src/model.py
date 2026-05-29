# src/model.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Define the LSTM model architecture using OOP
#
# WHY OOP (class-based)?
# - Industry standard: wrapping models in classes makes them
#   reusable, testable, and easy to extend
# - You can swap architectures without changing training code
# - PhD research: easy to subclass for Attention-LSTM, BiLSTM, etc.
# ─────────────────────────────────────────────────────────────

import numpy as np
import tensorflow as tf
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from config import (LSTM_UNITS_1, LSTM_UNITS_2, DENSE_UNITS, DROPOUT_RATE,
                    EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE,
                    SEQUENCE_LENGTH, MODEL_SAVE_PATH, RANDOM_SEED)

# Set seeds for reproducibility
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


class RetailLSTM:
    """
    Stacked LSTM model for retail sales forecasting.

    ARCHITECTURE EXPLAINED:
    ┌─────────────────────────────────────────────┐
    │ Input: (batch, 12 weeks, 1 feature)         │
    │   ↓                                         │
    │ LSTM Layer 1 (128 units, return_seq=True)   │
    │   captures short-term weekly patterns       │
    │   ↓                                         │
    │ Dropout 20%  (prevents overfitting)         │
    │   ↓                                         │
    │ LSTM Layer 2 (64 units)                     │
    │   captures longer seasonal trends           │
    │   ↓                                         │
    │ Dropout 20%                                 │
    │   ↓                                         │
    │ Dense 32 (ReLU — learns non-linear combos)  │
    │   ↓                                         │
    │ Output: 1 value (next week's scaled revenue)│
    └─────────────────────────────────────────────┘
    """

    def __init__(self,
                 seq_length=SEQUENCE_LENGTH,
                 lstm1=LSTM_UNITS_1,
                 lstm2=LSTM_UNITS_2,
                 dense=DENSE_UNITS,
                 dropout=DROPOUT_RATE,
                 lr=LEARNING_RATE):

        # Store hyperparameters as instance variables
        self.seq_length = seq_length
        self.lstm1      = lstm1
        self.lstm2      = lstm2
        self.dense      = dense
        self.dropout    = dropout
        self.lr         = lr
        self.model      = None          # Will hold the Keras model
        self.history    = None          # Will hold training history

        # Build the model immediately on instantiation
        self._build()

    def _build(self):
        """
        Constructs the Keras Sequential model.

        WHY Sequential?
        Our data flows in one direction: input → LSTM1 → LSTM2 → Output.
        No branches. Sequential is clean and readable for this topology.
        """

        # Sequential: layers are stacked top to bottom
        self.model = Sequential([

            # Define input shape explicitly — good practice for debugging
            # Shape: (timesteps=12, features=1)
            Input(shape=(self.seq_length, 1)),

            # ── LSTM Layer 1 ────────────────────────────────
            # units=128: number of LSTM memory cells
            # return_sequences=True: passes output at EVERY timestep
            #   to the next LSTM layer (not just the final timestep)
            # WHY return_sequences=True for layer 1?
            #   Layer 2 needs a sequence as input, not a single vector
            LSTM(self.lstm1, return_sequences=True),

            # Dropout: randomly zeros 20% of outputs during training
            # WHY? Prevents overfitting — model can't memorise training data
            # Only active during training, turned OFF during inference
            Dropout(self.dropout),

            # ── LSTM Layer 2 ────────────────────────────────
            # units=64: smaller than layer 1 (compression / abstraction)
            # return_sequences=False (default): only outputs the FINAL
            #   timestep, giving a single context vector to Dense layer
            LSTM(self.lstm2, return_sequences=False),

            Dropout(self.dropout),

            # ── Dense Layer ─────────────────────────────────
            # Fully-connected layer with ReLU activation
            # WHY ReLU? Introduces non-linearity — lets model learn
            # complex patterns that aren't just linear combinations
            # WHY 32 units? Acts as a bottleneck before final prediction
            Dense(self.dense, activation="relu"),

            # ── Output Layer ────────────────────────────────
            # 1 unit = predicts ONE value (next week's revenue, scaled)
            # No activation = linear output, appropriate for regression
            Dense(1)
        ])

        # Compile: specify optimizer and loss function
        # Adam: adaptive learning rate — best default for LSTM
        # MSE (mean squared error): standard regression loss
        #   penalises large errors more heavily than MAE
        self.model.compile(
            optimizer=Adam(learning_rate=self.lr),
            loss="mse",
            metrics=["mae"]          # Also track Mean Absolute Error
        )

        print("Model architecture:")
        self.model.summary()

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Trains the model with callbacks for smart stopping.

        CALLBACKS EXPLAINED:
        1. EarlyStopping  — stops training when val_loss stops improving
           WHY: Prevents overfitting; saves time on unnecessary epochs
           patience=10 means: stop after 10 epochs with no improvement

        2. ModelCheckpoint — saves the BEST model to disk, not the last
           WHY: The last epoch is often slightly overfit; best is safer

        3. ReduceLROnPlateau — halves learning rate when stuck
           WHY: Sometimes the model just needs smaller steps to improve
        """

        # Use a portion of training data as validation if none provided
        if X_val is None:
            val_data = None
            validation_split = 0.1       # 10% of train → validation
        else:
            val_data = (X_val, y_val)
            validation_split = 0.0

        callbacks = [
            EarlyStopping(
                monitor="val_loss",      # Watch validation loss
                patience=PATIENCE,       # Stop after N bad epochs
                restore_best_weights=True  # Roll back to best epoch
            ),
            ModelCheckpoint(
                filepath=MODEL_SAVE_PATH,
                monitor="val_loss",
                save_best_only=True,     # Only save when val_loss improves
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,              # Halve the learning rate
                patience=5,              # After 5 bad epochs
                min_lr=1e-6,
                verbose=1
            )
        ]

        os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

        print("\n=== TRAINING ===")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=validation_split,
            validation_data=val_data,
            callbacks=callbacks,
            verbose=1
        )

        print("=== TRAINING COMPLETE ===\n")
        return self.history

    def predict(self, X):
        """
        Generates predictions for input sequences X.
        Returns a flat numpy array of scaled predictions.
        """
        # .flatten() converts shape (n,1) → (n,) for easier handling
        return self.model.predict(X).flatten()

    def save(self, path=MODEL_SAVE_PATH):
        """Saves the full model (architecture + weights) to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Model saved to: {path}")

    @classmethod
    def load(cls, path=MODEL_SAVE_PATH):
        """
        Loads a saved model from disk.
        WHY classmethod? Can call RetailLSTM.load() without instantiating first
        """
        instance = cls.__new__(cls)     # Create instance without calling __init__
        instance.model = load_model(path)
        instance.history = None
        print(f"Model loaded from: {path}")
        return instance
