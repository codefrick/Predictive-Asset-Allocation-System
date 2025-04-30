# src/predict_future_prices.py

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import os

def load_recent_data(folder_path, window_size=60):
    data_dict = {}
    for filename in os.listdir(folder_path):
        if filename.endswith('.csv'):
            ticker = filename.split('.')[0]
            df = pd.read_csv(os.path.join(folder_path, filename))
            df_close = df[['Close']]
            data_dict[ticker] = df_close
    return data_dict

def predict_next_days(model, recent_data, window_size=60, future_days=30):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(recent_data)

    predictions = []
    current_input = scaled_data[-window_size:].reshape(1, window_size, 1)

    for _ in range(future_days):
        pred = model.predict(current_input, verbose=0)[0][0]
        predictions.append(pred)
        # Update input window
        current_input = np.append(current_input[:, 1:, :], [[[pred]]], axis=1)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    return predictions

if __name__ == "__main__":
    window_size = 60
    future_days = 30

    model = load_model('models/stock_price_lstm.h5')
    stock_data = load_recent_data('data/stock_prices')

    future_predictions = {}

    for ticker, df_close in stock_data.items():
        preds = predict_next_days(model, df_close.values, window_size, future_days)
        future_predictions[ticker] = preds

    # Save predictions
    os.makedirs('data/future_predictions', exist_ok=True)
    for ticker, preds in future_predictions.items():
        pd.DataFrame(preds, columns=['PredictedClose']).to_csv(f"data/future_predictions/{ticker}_future.csv", index=False)

    print("Future price prediction for all stocks saved.")
