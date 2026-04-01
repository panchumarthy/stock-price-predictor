"""
model_lstm.py
-------------
LSTM (Long Short-Term Memory) deep learning model for stock prediction.

Unlike tree-based models, LSTMs are designed specifically for sequential
data. They maintain a "memory" across time steps, allowing them to learn
patterns like trends and seasonality in price history.
"""

import numpy as np
from tensorflow.keras.models import Sequential, load_model as keras_load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import os


SEQ_LEN = 60   # How many past trading days to use per prediction


def build_lstm_model(seq_len: int, n_features: int) -> Sequential:
    """
    Build a stacked LSTM neural network.

    Architecture:
        Input  → LSTM(128) → Dropout → LSTM(64) → Dropout → Dense(32) → Dense(1)

    The Dropout layers (randomly zero-out neurons during training) help
    prevent the model from memorizing the training data (overfitting).

    Args:
        seq_len:    Number of time steps per input sequence
        n_features: Number of feature columns

    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        Input(shape=(seq_len, n_features)),

        # First LSTM layer — return_sequences=True passes output to next LSTM
        LSTM(128, return_sequences=True),
        Dropout(0.2),

        # Second LSTM layer — captures higher-level temporal patterns
        LSTM(64, return_sequences=False),
        Dropout(0.2),

        # Fully connected layers to map LSTM output → single price prediction
        Dense(32, activation="relu"),
        Dense(1)   # Output: next day's scaled Close price
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mean_squared_error"
    )

    print("🧠 LSTM model architecture:")
    model.summary()
    return model


def train_lstm(model, X_train: np.ndarray, y_train: np.ndarray,
               epochs: int = 50, batch_size: int = 32):
    """
    Train the LSTM model with early stopping.

    Early stopping halts training when validation loss stops improving,
    preventing overfitting without needing to guess the right epoch count.

    Args:
        model:      Compiled Keras model from build_lstm_model()
        X_train:    Shape (n_samples, seq_len, n_features)
        y_train:    Shape (n_samples,) — next-day Close prices
        epochs:     Maximum training epochs
        batch_size: Samples per gradient update

    Returns:
        Keras History object (contains loss curves for plotting)
    """
    print(f"\n🚀 Training LSTM (up to {epochs} epochs, early stopping enabled)...")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,          # Stop if no improvement for 10 epochs
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,           # Halve learning rate on plateau
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,    # Use last 10% of training set for validation
        callbacks=callbacks,
        verbose=1
    )

    print("✅ LSTM training complete.")
    return history


def predict_lstm(model, X_test: np.ndarray) -> np.ndarray:
    """
    Generate predictions from the trained LSTM.

    Args:
        model:  Trained Keras model
        X_test: Shape (n_samples, seq_len, n_features)

    Returns:
        1D numpy array of predicted scaled Close prices
    """
    preds = model.predict(X_test, verbose=0).flatten()
    return preds


def save_lstm(model, path: str):
    """Save the trained LSTM model to disk in Keras format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"💾 LSTM model saved to {path}")


def load_lstm(path: str):
    """Load a previously saved LSTM model from disk."""
    model = keras_load_model(path)
    print(f"📂 LSTM model loaded from {path}")
    return model
