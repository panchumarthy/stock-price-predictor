"""
data_loader.py
--------------
Downloads and preprocesses historical stock data using yfinance.
This module handles all data fetching and feature engineering.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def download_stock_data(ticker: str, start: str = "2018-01-01", end: str = None) -> pd.DataFrame:
    """
    Download historical OHLCV data for a given stock ticker.

    Args:
        ticker: Stock symbol, e.g. "AAPL"
        start:  Start date string "YYYY-MM-DD"
        end:    End date string "YYYY-MM-DD" (defaults to today)

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume
    """
    print(f"📥 Downloading data for {ticker}...")
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol and date range.")

    # yfinance ≥0.2.40 returns a MultiIndex (metric, ticker) when downloading
    # a single ticker. Flatten it to a plain single-level column index.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.dropna(inplace=True)
    print(f"✅ Downloaded {len(df)} rows from {df.index[0].date()} to {df.index[-1].date()}")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add common technical indicators as new feature columns.

    Indicators added:
        - SMA_20 / SMA_50: Simple Moving Averages
        - EMA_20:          Exponential Moving Average
        - RSI:             Relative Strength Index (14-day)
        - MACD / Signal:   Moving Average Convergence Divergence
        - BB_upper/lower:  Bollinger Bands (20-day, 2σ)
        - Daily_Return:    Percent change in Close
        - Volatility:      10-day rolling std of Daily_Return
    """
    df = df.copy()
    close = df["Close"]

    # --- Moving Averages ---
    df["SMA_20"] = close.rolling(window=20).mean()
    df["SMA_50"] = close.rolling(window=50).mean()
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # --- RSI (Relative Strength Index) ---
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # --- MACD ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # --- Bollinger Bands ---
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_lower"] = sma20 - 2 * std20

    # --- Returns & Volatility ---
    df["Daily_Return"] = close.pct_change()
    df["Volatility"] = df["Daily_Return"].rolling(10).std()

    df.dropna(inplace=True)
    return df


def prepare_features(df: pd.DataFrame, target_col: str = "Close"):
    """
    Scale features and split into train/test sets.

    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_cols
    """
    feature_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "SMA_20", "SMA_50", "EMA_20", "RSI",
        "MACD", "MACD_Signal", "BB_upper", "BB_lower",
        "Daily_Return", "Volatility"
    ]

    data = df[feature_cols].copy()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    scaled_df = pd.DataFrame(scaled, columns=feature_cols, index=df.index)

    # 80/20 train-test split (no shuffle — time series order matters!)
    split = int(len(scaled_df) * 0.8)
    train = scaled_df.iloc[:split]
    test  = scaled_df.iloc[split:]

    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test  = test.drop(columns=[target_col])
    y_test  = test[target_col]

    return X_train, X_test, y_train, y_test, scaler, feature_cols


def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 60):
    """
    Convert flat feature arrays into overlapping time-series sequences
    required by LSTM models.

    Each sample is `seq_len` consecutive rows of features,
    and the label is the Close price of the next day.

    Args:
        X:       2D numpy array of shape (n_samples, n_features)
        y:       1D numpy array of Close prices
        seq_len: Number of past days to look back

    Returns:
        Xs: shape (n, seq_len, n_features)
        ys: shape (n,)
    """
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)
