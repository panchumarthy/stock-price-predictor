# 📈 Stock Price Predictor: ML vs Deep Learning

A beginner-friendly Python project that downloads real stock data, engineers technical indicators, and compares three machine learning models — **Random Forest**, **XGBoost**, and **LSTM** — for next-day price prediction.

> Built as a portfolio project to learn financial ML, time-series modeling, and model comparison techniques.

---

## 🖼️ Sample Outputs

| Chart | Description |
|---|---|
| `AAPL_price_history.png` | Historical close price + volume |
| `AAPL_technical_indicators.png` | RSI, MACD, Bollinger Bands |
| `AAPL_predictions.png` | All 3 models vs actual prices |
| `AAPL_model_comparison.png` | RMSE / MAE / R² bar chart |
| `AAPL_feature_importance.png` | What drove RF & XGBoost |
| `AAPL_lstm_loss.png` | LSTM training curve |

---

## 🗂️ Project Structure

```
stock-price-predictor/
│
├── main.py                  # Entry point — runs the full pipeline
├── requirements.txt
│
├── src/
│   ├── data_loader.py       # yfinance download + technical indicators
│   ├── model_ml.py          # Random Forest & XGBoost training/eval
│   ├── model_lstm.py        # LSTM neural network (Keras/TensorFlow)
│   └── visualize.py         # All matplotlib charts
│
└── outputs/                 # Generated charts (auto-created)
```

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/stock-price-predictor.git
cd stock-price-predictor
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Default: Apple (AAPL), data from 2018
python main.py

# Custom ticker and date range
python main.py --ticker MSFT --start 2019-01-01

# Limit LSTM epochs for faster testing
python main.py --ticker TSLA --epochs 20
```

All charts are saved automatically to the `outputs/` folder.

---

## 🤖 Models Explained

### Random Forest
An ensemble of decision trees trained on independent daily snapshots. Each tree sees a random subset of features and data; their predictions are averaged. Fast to train and highly interpretable via feature importances.

### XGBoost
A gradient-boosted tree algorithm that builds trees sequentially — each new tree focuses on correcting the errors made by previous ones. Often achieves state-of-the-art results on tabular data with minimal tuning.

### LSTM (Long Short-Term Memory)
A recurrent neural network designed for sequential data. It processes 60 days of price history at a time, maintaining a "memory" of past patterns to predict the next day's price. More complex to train but can capture temporal dependencies that tree models miss.

---

## 📊 Feature Engineering

The following technical indicators are automatically computed and used as model features:

| Feature | Description |
|---|---|
| `SMA_20 / SMA_50` | Simple Moving Averages (trend) |
| `EMA_20` | Exponential Moving Average (recent bias) |
| `RSI` | Relative Strength Index (momentum, 0–100) |
| `MACD / Signal` | Trend-following momentum indicator |
| `BB_upper / BB_lower` | Bollinger Bands (volatility range) |
| `Daily_Return` | Day-over-day percentage change |
| `Volatility` | 10-day rolling std of daily returns |

---

## 📐 Evaluation Metrics

| Metric | Meaning |
|---|---|
| **RMSE** | Root Mean Squared Error — penalizes large errors more heavily |
| **MAE** | Mean Absolute Error — average absolute difference |
| **R²** | How much variance the model explains (1.0 = perfect) |

> ⚠️ **Important:** All metrics are computed on *scaled* (MinMax normalized) values. This is intentional — it keeps metrics comparable across different stocks with different price ranges.

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Stock prices are influenced by countless unpredictable factors. The models here do **not** constitute financial advice and should **not** be used for actual trading decisions.

---

## 💡 Ideas for Extension

- [ ] Add a `predict_tomorrow.py` script that forecasts the next trading day
- [ ] Try `Prophet` (Facebook's time-series model) as a fourth comparison
- [ ] Add Sharpe Ratio and drawdown analysis
- [ ] Build a Streamlit dashboard for interactive exploration
- [ ] Add sentiment analysis using news headlines (FinBERT)
- [ ] Hyperparameter tuning with Optuna

---

## 🛠️ Tech Stack

- **Data:** `yfinance`, `pandas`, `numpy`
- **ML:** `scikit-learn` (Random Forest), `xgboost`
- **Deep Learning:** `TensorFlow` / `Keras` (LSTM)
- **Visualization:** `matplotlib`

---

## 📄 License

MIT License — free to use, modify, and distribute.
