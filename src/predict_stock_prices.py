# src/predict_stock_prices.py

import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from tensorflow.keras.losses import MeanSquaredError


def load_all_stock_data(folder_path):
    dataframes = []
    for filename in os.listdir(folder_path):
        if filename.endswith('.csv'):
            df = pd.read_csv(os.path.join(folder_path, filename))
            df = df[['Close']]
            dataframes.append(df)
    return dataframes


def create_sequences(data, window_size):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i])
        y.append(data[i])
    return np.array(X), np.array(y)


if __name__ == "__main__":
    folder = 'data/stock_prices'
    window_size = 60

    all_data = load_all_stock_data(folder)

    X_total, y_total = [], []
    scaler = MinMaxScaler()

    for df in all_data:
        scaled = scaler.fit_transform(df)
        X, y = create_sequences(scaled, window_size)
        X_total.append(X)
        y_total.append(y)

    X_total = np.vstack(X_total)
    y_total = np.vstack(y_total)

    print(f"Training data shape: {X_total.shape}")

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X_total, y_total, test_size=0.2, random_state=42)

    # Build LSTM Model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(window_size, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss=MeanSquaredError())

    # Early stopping
    es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=[es]
    )

    # Save Model
    model.save('models/stock_price_lstm.h5')

    # Save training history
    pd.DataFrame(history.history).to_csv('models/lstm_training_history.csv', index=False)
    print("Model training complete and saved.")
