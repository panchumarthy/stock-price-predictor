"""
main.py
-------
Entry point for the Stock Price Prediction project.

This script orchestrates the full pipeline:
    1. Download stock data
    2. Add technical indicators
    3. Train Random Forest, XGBoost, and LSTM models
    4. Evaluate and compare all three
    5. Generate and save all charts to /outputs/

Usage:
    python main.py                        # Defaults: AAPL, 2018-01-01
    python main.py --ticker MSFT
    python main.py --ticker TSLA --start 2020-01-01
"""

import argparse
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_loader  import download_stock_data, add_technical_indicators, prepare_features, make_sequences
from src.model_ml     import train_random_forest, train_xgboost, evaluate_model, get_feature_importance
from src.model_lstm   import build_lstm_model, train_lstm, predict_lstm, SEQ_LEN
from src.visualize    import (
    plot_price_history, plot_technical_indicators,
    plot_predictions, plot_model_comparison,
    plot_feature_importance, plot_lstm_loss
)


# ── CLI Arguments ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Stock Price Prediction: RF vs XGBoost vs LSTM")
    parser.add_argument("--ticker", type=str, default="AAPL",       help="Stock ticker symbol")
    parser.add_argument("--start",  type=str, default="2018-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end",    type=str, default=None,         help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--epochs", type=int, default=50,           help="Max LSTM training epochs")
    return parser.parse_args()


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    ticker = args.ticker.upper()

    print(f"\n{'='*60}")
    print(f"  Stock Price Predictor  |  {ticker}")
    print(f"{'='*60}\n")

    # ── Step 1: Data ──────────────────────────────────────────────
    df_raw = download_stock_data(ticker, start=args.start, end=args.end)
    df     = add_technical_indicators(df_raw)

    plot_price_history(df, ticker)
    plot_technical_indicators(df, ticker)

    # ── Step 2: Prepare features ──────────────────────────────────
    X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_features(df)
    feature_input_cols = [c for c in feature_cols if c != "Close"]

    print(f"\n📐 Training set: {len(X_train)} days | Test set: {len(X_test)} days")

    # ── Step 3: Train ML models ───────────────────────────────────
    rf_model  = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    rf_results  = evaluate_model(rf_model,  X_test, y_test, "Random Forest")
    xgb_results = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    rf_imp  = get_feature_importance(rf_model,  feature_input_cols, "Random Forest")
    xgb_imp = get_feature_importance(xgb_model, feature_input_cols, "XGBoost")

    plot_feature_importance(rf_imp, xgb_imp, ticker)

    # ── Step 4: Train LSTM ────────────────────────────────────────
    # Convert flat features → overlapping time-series sequences
    X_all = np.concatenate([X_train.values, X_test.values], axis=0)
    y_all = np.concatenate([y_train.values, y_test.values], axis=0)

    X_seq, y_seq = make_sequences(X_all, y_all, seq_len=SEQ_LEN)

    # Align with the ML test indices (accounting for sequence offset)
    train_seq_end = len(X_train) - SEQ_LEN
    X_train_seq = X_seq[:train_seq_end]
    y_train_seq = y_seq[:train_seq_end]
    X_test_seq  = X_seq[train_seq_end:]
    y_test_seq  = y_seq[train_seq_end:]

    lstm_model = build_lstm_model(seq_len=SEQ_LEN, n_features=X_train.shape[1])
    history    = train_lstm(lstm_model, X_train_seq, y_train_seq, epochs=args.epochs)
    lstm_preds = predict_lstm(lstm_model, X_test_seq)

    lstm_rmse = np.sqrt(mean_squared_error(y_test_seq, lstm_preds))
    lstm_mae  = mean_absolute_error(y_test_seq, lstm_preds)
    lstm_r2   = r2_score(y_test_seq, lstm_preds)

    print(f"\n📊 LSTM Results (on scaled data):")
    print(f"   RMSE : {lstm_rmse:.6f}")
    print(f"   MAE  : {lstm_mae:.6f}")
    print(f"   R²   : {lstm_r2:.4f}")

    plot_lstm_loss(history, ticker)

    # ── Step 5: Compare all three models ─────────────────────────
    # Align ML test predictions to same length as LSTM test set
    ml_offset = len(y_test) - len(y_test_seq)
    rf_preds_aligned  = rf_results["predictions"][ml_offset:]
    xgb_preds_aligned = xgb_results["predictions"][ml_offset:]

    test_dates = df.index[-len(y_test_seq):]

    all_metrics = {
        "Random Forest": {"rmse": rf_results["rmse"],  "mae": rf_results["mae"],  "r2": rf_results["r2"]},
        "XGBoost":       {"rmse": xgb_results["rmse"], "mae": xgb_results["mae"], "r2": xgb_results["r2"]},
        "LSTM":          {"rmse": lstm_rmse,            "mae": lstm_mae,           "r2": lstm_r2},
    }

    plot_predictions(
        dates=test_dates,
        y_actual=y_test_seq,
        predictions={
            "Random Forest": rf_preds_aligned,
            "XGBoost":       xgb_preds_aligned,
            "LSTM":          lstm_preds,
        },
        ticker=ticker
    )

    plot_model_comparison(all_metrics, ticker)

    # ── Final Summary ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS — {ticker}")
    print(f"{'='*60}")
    header = f"{'Model':<16} {'RMSE':>10} {'MAE':>10} {'R²':>8}"
    print(header)
    print("-" * len(header))
    for name, m in all_metrics.items():
        print(f"{name:<16} {m['rmse']:>10.6f} {m['mae']:>10.6f} {m['r2']:>8.4f}")
    print(f"\n📁 All charts saved to /outputs/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
