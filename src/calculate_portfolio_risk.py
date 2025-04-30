# src/calculate_portfolio_risk.py

import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

folder_path = 'data/future_predictions'
os.makedirs(folder_path, exist_ok=True)

def predict_next_days(model, data, window_size=60, future_days=30):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    
    X_input = scaled_data[-window_size:].reshape(1, window_size, 1)
    predictions = []
    for _ in range(future_days):
        pred = model.predict(X_input, verbose=0)[0][0]
        predictions.append(pred)
        X_input = np.append(X_input[:, 1:, :], [[[pred]]], axis=1)
    
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

def calculate_returns_and_volatility(folder):
    returns = {}
    volatility = {}
    
    for filename in os.listdir(folder):
        if filename.endswith('.csv'):
            ticker = filename.split('_')[0]
            df = pd.read_csv(os.path.join(folder, filename))
            prices = df['Predicted Close'].values
            daily_returns = np.diff(prices) / prices[:-1]
            returns[ticker] = np.mean(daily_returns)
            volatility[ticker] = np.std(daily_returns)
    
    return returns, volatility

if __name__ == "__main__":
    print("✅ Loading LSTM model...")
    model = load_model('models/stock_price_lstm.h5')
    price_folder = 'data/stock_prices'
    future_days = 30
    window_size = 60

    print("🚀 Predicting future stock prices...")
    for filename in os.listdir(price_folder):
        if filename.endswith('.csv'):
            ticker = filename.replace('.csv', '')
            df = pd.read_csv(os.path.join(price_folder, filename))
            future_prices = predict_next_days(model, df['Close'], window_size, future_days)
            pd.DataFrame(future_prices, columns=['Predicted Close']).to_csv(
                f"{folder_path}/{ticker}_future.csv", index=False
            )

    print("📊 Calculating returns and volatility...")
    returns, volatility = calculate_returns_and_volatility(folder_path)

    pd.DataFrame.from_dict(returns, orient='index', columns=['Expected Return']) \
        .to_csv('data/expected_returns.csv')
    pd.DataFrame.from_dict(volatility, orient='index', columns=['Expected Volatility']) \
        .to_csv('data/expected_volatility.csv')

    print("✅ Done. Returns and volatility saved.")
