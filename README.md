
# 🧠 Financial Risk Score & Portfolio Optimization Platform

## 📌 Overview

This project is a comprehensive financial intelligence dashboard built with **Streamlit** that:

- Predicts a user's **financial risk score** using a stacking machine learning model.
- Recommends an **optimized investment portfolio** using **LSTM-predicted returns** and **Efficient CVaR optimization**.
- Dynamically allocates stocks based on user’s **risk appetite** (Aggressive, Moderate, Conservative).

## 📂 Project Structure

```
├── app.py                         # Main Streamlit app
├── run_everything.py             # CLI script to run entire pipeline
├── src/
│   ├── download_stock_data.py    # Downloads historical stock data via yFinance
│   ├── predict_stock_prices.py   # Trains LSTM model on all stocks
│   ├── calculate_portfolio_risk.py # Predicts future prices and calculates return/volatility
│   ├── evaluate_lstm_model.py    # Evaluates LSTM training and validation loss
│   ├── predict_future_prices.py  # Standalone future price predictor
│   ├── allocate_portfolio.py     # Allocates based on risk score using precomputed stats
├── models/
│   ├── stock_price_lstm.h5       # Pretrained LSTM model
│   ├── final_top15_stacking_model.pkl # Risk score prediction model
│   └── lstm_training_history.csv # Training log of LSTM
├── data/
│   ├── stock_prices/             # Folder with CSVs of raw stock data
│   ├── future_predictions/       # LSTM-generated future price predictions
│   ├── expected_returns.csv      # Expected returns per stock (from LSTM)
│   └── expected_volatility.csv   # Expected volatilities per stock (from LSTM)
├── reports/
│   └── *.txt                     # LSTM performance reports for each stock
└── README.md                     # 🔹 You are here
```

## 💡 Key Features

### 📈 LSTM-Based Stock Forecasting
- Unified LSTM model trained on all stocks.
- Input: 60-day rolling window; Output: next 30 days' prices.
- Stored in `models/stock_price_lstm.h5`.

### 🔍 Financial Risk Score Prediction
- Input features from user's financial data (income, credit, debt ratios, etc.).
- Output: Predicted risk score (0 = high risk appetite, 100 = low).
- Model: Stacking ensemble trained and saved as `final_top15_stacking_model.pkl`.

### 📊 CVaR-Based Portfolio Optimization
- Uses PyPortfolioOpt’s **EfficientCVaR** optimizer.
- Risk score mapped to target CVaR:
  - 0–40 → Aggressive (CVaR = 0.10)
  - 41–60 → Moderate (CVaR = 0.07)
  - 61–100 → Conservative (CVaR = 0.05)

## ▶️ How to Run

1. 📦 Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. 🚀 Run full pipeline:
   ```bash
   python run_everything.py
   ```

   This:
   - Downloads stock data
   - Trains LSTM model
   - Predicts future prices
   - Calculates returns & volatilities
   - Launches the Streamlit app

3. 🌐 Visit:
   ```
   http://localhost:8501
   ```

## 📉 Performance Evaluation

Use `evaluate_lstm_model.py` to view training vs validation loss curves:

```bash
python src/evaluate_lstm_model.py
```

Each stock's forecast performance (MAE, RMSE, R²) is saved in `/reports/*.txt`.

## ⚙️ Core Logic Flow

1. **Data Ingestion**:  
   `download_stock_data.py` pulls historical stock prices.

2. **LSTM Model Training**:  
   `predict_stock_prices.py` trains one model on all stocks using windowed sequences.

3. **Future Forecasting**:  
   `calculate_portfolio_risk.py` uses the LSTM model to generate 30-day forecasts and computes:
   - Mean daily return
   - Daily volatility

4. **Portfolio Allocation**:  
   `allocate_portfolio.py` assigns weights based on risk score using simplified equal allocation strategy, or  
   `app.py` does CVaR optimization using PyPortfolioOpt.

5. **User App Interface**:  
   `app.py` provides a sleek dashboard where users:
   - Enter financial info
   - Get a risk score
   - View personalized investment portfolio

## 🛠 Future Enhancements

- Add dynamic **LSTM retraining** using most recent data.
- Allow users to select allocation strategy (CVaR vs MPT).
- Add performance chart for selected portfolio.
- Introduce **explainability** (SHAP/feature importances) for risk model.
- Add **backtesting** functionality using historical test sets.

## 📧 Author

Developed by [Your Name Here]  
Contact: [you@example.com]  
License: MIT
