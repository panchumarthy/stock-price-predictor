"""
visualize.py
------------
All plotting functions for the stock prediction project.
Saves charts to the /outputs/ folder and optionally displays them.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import os

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Clean, consistent style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#0d1117",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.6,
    "font.family":      "monospace",
})

COLORS = {
    "actual":  "#58a6ff",
    "rf":      "#3fb950",
    "xgb":    "#f78166",
    "lstm":   "#d2a8ff",
    "neutral": "#8b949e",
}


def plot_price_history(df: pd.DataFrame, ticker: str):
    """Plot raw Close price history with volume bars."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{ticker} — Price History", fontsize=16, color="#e6edf3", y=0.98)

    ax1.plot(df.index, df["Close"], color=COLORS["actual"], linewidth=1.5, label="Close Price")
    ax1.fill_between(df.index, df["Close"], alpha=0.1, color=COLORS["actual"])
    ax1.set_ylabel("Price (USD)")
    ax1.legend()
    ax1.grid(True)

    ax2.bar(df.index, df["Volume"], color=COLORS["neutral"], alpha=0.5, width=1)
    ax2.set_ylabel("Volume")
    ax2.grid(True)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_price_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")


def plot_technical_indicators(df: pd.DataFrame, ticker: str):
    """4-panel chart: Price+MAs, RSI, MACD, Bollinger Bands."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
    fig.suptitle(f"{ticker} — Technical Indicators", fontsize=16, color="#e6edf3")

    # Panel 1: Price + Moving Averages
    axes[0].plot(df.index, df["Close"],  color=COLORS["actual"],  lw=1.5, label="Close")
    axes[0].plot(df.index, df["SMA_20"], color=COLORS["rf"],      lw=1,   label="SMA 20", alpha=0.8)
    axes[0].plot(df.index, df["SMA_50"], color=COLORS["xgb"],     lw=1,   label="SMA 50", alpha=0.8)
    axes[0].fill_between(df.index, df["BB_upper"], df["BB_lower"], alpha=0.1, color=COLORS["lstm"], label="Bollinger Bands")
    axes[0].set_ylabel("Price")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    # Panel 2: RSI
    axes[1].plot(df.index, df["RSI"], color=COLORS["lstm"], lw=1.5)
    axes[1].axhline(70, color=COLORS["xgb"],     linestyle="--", alpha=0.7, label="Overbought (70)")
    axes[1].axhline(30, color=COLORS["rf"],       linestyle="--", alpha=0.7, label="Oversold (30)")
    axes[1].set_ylabel("RSI")
    axes[1].set_ylim(0, 100)
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    # Panel 3: MACD
    macd_diff = df["MACD"] - df["MACD_Signal"]
    axes[2].plot(df.index, df["MACD"],        color=COLORS["actual"], lw=1.2, label="MACD")
    axes[2].plot(df.index, df["MACD_Signal"], color=COLORS["xgb"],    lw=1.2, label="Signal")
    axes[2].bar(df.index, macd_diff, color=np.where(macd_diff >= 0, COLORS["rf"], COLORS["neutral"]), alpha=0.5, width=1)
    axes[2].set_ylabel("MACD")
    axes[2].legend(fontsize=8)
    axes[2].grid(True)

    # Panel 4: Daily Returns
    axes[3].bar(df.index, df["Daily_Return"], color=np.where(df["Daily_Return"] >= 0, COLORS["rf"], COLORS["neutral"]), alpha=0.7, width=1)
    axes[3].set_ylabel("Daily Return")
    axes[3].grid(True)
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_technical_indicators.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")


def plot_predictions(dates, y_actual, predictions: dict, ticker: str):
    """
    Overlay actual vs. predicted prices for all models on one chart.

    Args:
        dates:       DatetimeIndex for the test set
        y_actual:    Ground-truth Close prices (scaled)
        predictions: dict like {"Random Forest": array, "XGBoost": array, "LSTM": array}
        ticker:      Stock symbol for title/filename
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_title(f"{ticker} — Model Predictions vs Actual", fontsize=15, color="#e6edf3")

    ax.plot(dates, y_actual, color=COLORS["actual"], lw=2, label="Actual", zorder=5)

    color_map = {"Random Forest": COLORS["rf"], "XGBoost": COLORS["xgb"], "LSTM": COLORS["lstm"]}
    for name, preds in predictions.items():
        ax.plot(dates, preds, color=color_map.get(name, "#ffffff"),
                lw=1.5, linestyle="--", label=name, alpha=0.85)

    ax.set_xlabel("Date")
    ax.set_ylabel("Scaled Close Price")
    ax.legend()
    ax.grid(True)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")


def plot_model_comparison(metrics: dict, ticker: str):
    """
    Bar chart comparing RMSE, MAE, and R² across all three models.

    Args:
        metrics: dict like {"Random Forest": {"rmse":..,"mae":..,"r2":..}, ...}
        ticker:  Stock symbol
    """
    model_names = list(metrics.keys())
    rmse_vals = [metrics[m]["rmse"] for m in model_names]
    mae_vals  = [metrics[m]["mae"]  for m in model_names]
    r2_vals   = [metrics[m]["r2"]   for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25
    bar_colors = [COLORS["rf"], COLORS["xgb"], COLORS["lstm"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{ticker} — Model Comparison", fontsize=15, color="#e6edf3")

    for ax, values, label, fmt in zip(
        axes,
        [rmse_vals, mae_vals, r2_vals],
        ["RMSE (lower = better)", "MAE (lower = better)", "R² (higher = better)"],
        [".6f", ".6f", ".4f"]
    ):
        bars = ax.bar(model_names, values, color=bar_colors, alpha=0.85, width=0.5)
        ax.set_title(label, fontsize=11)
        ax.grid(True, axis="y")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{v:{fmt}}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")


def plot_feature_importance(rf_imp: pd.DataFrame, xgb_imp: pd.DataFrame, ticker: str):
    """Side-by-side horizontal bar charts of feature importances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{ticker} — Feature Importances", fontsize=15, color="#e6edf3")

    for ax, df, color, name in [
        (ax1, rf_imp,  COLORS["rf"],  "Random Forest"),
        (ax2, xgb_imp, COLORS["xgb"], "XGBoost"),
    ]:
        top = df.head(10)
        ax.barh(top["Feature"][::-1], top["Importance"][::-1], color=color, alpha=0.85)
        ax.set_title(name)
        ax.set_xlabel("Importance")
        ax.grid(True, axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")


def plot_lstm_loss(history, ticker: str):
    """Plot LSTM training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(f"{ticker} — LSTM Training Loss", fontsize=14, color="#e6edf3")
    ax.plot(history.history["loss"],     color=COLORS["actual"], lw=2, label="Train Loss")
    ax.plot(history.history["val_loss"], color=COLORS["lstm"],   lw=2, label="Val Loss", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{ticker}_lstm_loss.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Saved: {path}")
